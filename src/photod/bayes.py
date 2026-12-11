from functools import partial
from pathlib import Path

import astropy.units as u
import jax
import jax.numpy as jnp
import nested_pandas as npd
import numpy as np
import pandas as pd
from lsdb.catalog.map_catalog import MapCatalog
from lsdb.core.search.region_search import MOCSearch
from mocpy import MOC

from photod.column_map.base import mapper_from_glossary
from photod.parameters import GlobalParams
from photod.priors import getPriorMapIndex, initializePriorGrid
from photod.results import BayesResults
from photod.stats import getMargDistr3D, getPosteriorQuantiles, getStats, multimodality, pnorm, smoothPdfs

cc = None


def set_column_mapping(variable_mapping: Path):
    """Set the module-global column map 'cc' from a glossary file."""
    global cc
    cc = mapper_from_glossary("CatalogColumnMap", "Reference catalog columns", variable_mapping)


set_column_mapping(Path(__file__).parent / "column_map" / "variables.yaml")

# Lengths of the A_r grid used when stars are grouped by the upper limit of their A_r prior. Each length is
# compiled once per process; grid values above a star's limit have zero prior and are left out.
AR_GRID_LENGTHS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
QUANTILE_NAMES = ("lo", "median", "hi")
# A batch holds a locus by A_r plane for each of its stars, so its memory is the batch size times the number
# of locus points times the length of the star's A_r grid. Bounding the bytes rather than that plane lets one
# batch size serve a locus of any size and a field of any extinction: bounding the plane alone leaves the
# locus to decide how much memory a run needs, and the full locus of DP2 on a deep A_r grid then asks for
# tens of gigabytes per batch.
# The budget is for one batch of one process, and a run has as many processes as it has workers. It is a
# bound worked out at BATCH_BYTES_PER_CELL, and the fit holds far less than that: at 16 GB a DP2 process
# peaked at 6.2 GB of GPU memory, and two of them shared an 80 GB H100 at 18 GB. Large batches are what make
# the fit fast, the stars on a deep A_r grid most of all, so a GPU with less memory, or one shared with other
# work, is the case for giving a run less rather than the default.
BATCH_BYTES = 16 << 30
BATCH_BYTES_PER_CELL = 12  # the posterior in float32, and the temporaries it is built from
# Bits of the fit_flags column. Each states a fact about the row that holds whatever the science: the fit was
# not run, an input was missing, or a number is a grid limit or a grid artefact rather than a measurement. How
# good an answer is (chi2min, multimodality, the shape columns) is left to columns, for the user to cut on.
# Bits 1 and 2 (a poor fit at chi2 > 100, a lopsided Mr posterior) are no longer set, and bits 256 to 4096
# are left free because the white-dwarf branch uses them.
FLAG_FEH_LOW_EDGE = 4  # [Fe/H] is against the metal-poor end of the grid, so it is a limit, not a measurement
FLAG_AR_EDGE = 8  # A_r is against the top of its grid, and the distance goes wrong with it
FLAG_COLOR_MISSING = 16  # at least one colour had no measurement and carried no weight in the fit
FLAG_NO_MAGNITUDE = 32  # no r magnitude, so neither a prior map nor a distance: the row carries no estimate
FLAG_NO_PRIOR = 64  # no prior map for this part of the sky, so the fit was never run: no estimate either
FLAG_COLLAPSED = 128  # the posterior fell into a single grid cell: precise-looking and not to be trusted
FLAG_FEH_HIGH_EDGE = 8192  # [Fe/H] is against the metal-rich end of the grid
# one bit per colour of GlobalParams.fitColors, in that order, for a colour that was not measured: on DP2
# u-g 16384, g-r 32768, r-i 65536, i-z 131072, z-y 262144. Bit 16 is set whenever any of them is.
FLAG_COLOR_MISSING_FIRST = 16384
COLLAPSED_WIDTH = 0.1  # half-width of the Qr interval below which an answer is collapsed, not precise
MISSING_COLOR_ERR = 1.0  # a colour whose error is above this is effectively unmeasured: the fit weighs it
# by 1 / err^2 like any other, which against a well measured colour is a ten-thousandth of the weight or less.
# A colour or an error that is not a number is unmeasured as well, and weighs nothing at all.


def makeBayesEstimates3d(
    starsData: npd.NestedFrame,
    priorGrid: np.ndarray,
    globalParams: GlobalParams,
    batchSize: int = 100,
    returnPosteriors: bool = False,
    batchBytes: int = None,
    returnMarginals: bool = False,
):
    """Posterior statistics for all stars of a catalog partition.

    Parameters
    ----------
    starsData : DataFrame
        Fitted colors and their errors (<color>Err), observed r magnitude, object id and coordinates, and the
        dust-map A_r column when globalParams.ArMapColumn is set.
    priorGrid : array of shape (number of r bins, number of locus points)
        Prior maps interpolated onto the locus, from priors.initializePriorGrid.
    globalParams : GlobalParams
        Locus, color model, A_r grid and A_r prior settings.
    batchBytes : int, optional
        Memory one batch may take, BATCH_BYTES by default. It is the budget of one process, so a run of
        several workers needs that many times more.
    batchSize : int
        Number of stars computed together, as an upper bound: a batch is also kept within batchBytes, which
        for a large locus or a deep A_r grid is the limit that applies. 50-100 is a good choice on a CPU, a
        few hundred to a few thousand on a GPU.
    returnPosteriors : bool
        Also return the prior, likelihood and posterior cubes and their marginal distributions. Meant for
        inspecting a few stars.
    returnMarginals : bool
        Also return each star's one-dimensional posteriors, in results.marginals: of the locus coordinate,
        [Fe/H], A_r, Qr = Mr + A_r (the distance modulus turned round, r - DM) and, with
        globalParams.computeMrTrue, the true Mr, each normalised to a sum of one over its grid, the grids in
        results.marginalGrids. About 26 kB per star on the DP2 grid, so meant for runs of thousands of stars
        rather than a survey.

    Returns
    -------
    estimatesDf : DataFrame
        The columns and types of getEstimatesMeta: object id, position and r magnitude, chi2min, the flags,
        the multimodality, and the 16th/50th/84th percentiles and standard deviation of the locus coordinate,
        [Fe/H], A_r and the distance modulus (and of the true Mr when globalParams.computeMrTrue), and the
        non-gaussianity and asymmetry of the absolute magnitude, [Fe/H], A_r and the distance modulus.
    results : BayesResults
        chi2min and every statistic computed, which also holds Qr, written to no column.
    """
    colors, colorsErr, priorIndices, arMax, rmag, curveIndex, arMap = getColorsAndPriorIndices(
        starsData, globalParams
    )
    nStars = colors.shape[0]
    if nStars == 0:
        meta = getEstimatesMeta(globalParams.computeMrTrue).reset_index(drop=True)
        return meta, BayesResults(meta[cc.chi_sq_min].to_numpy(), {})

    logPriorGrid = _logPrior(priorGrid, globalParams)
    if returnPosteriors:
        gridLength = np.full(nStars, globalParams.Ar1d.size)
    else:
        gridLength = _arGridLengths(arMax, globalParams.Ar1d)

    # fixed-size batches, the last one padded with copies of a star, so that nothing is recompiled from one
    # partition to the next. The size must not depend on how many stars the partition holds: a survey has
    # partitions of every size, and letting each choose its own compiles a kernel for each of them, which
    # costs far more than padding a small partition up to a full batch ever saves.
    batchSize = int(max(1, batchSize))
    batches = []
    for nAr in np.unique(gridLength):
        stars = np.where(gridLength == nAr)[0]
        size = max(1, min(batchSize, _batchLimit(globalParams, int(nAr), batchBytes)))
        if returnPosteriors:
            # the cubes are as large as the batch, so a handful of stars must not pay for a full one
            size = min(size, stars.size)
        args = jax.device_put(globalParams.starArgs(int(nAr)))
        stars = np.concatenate([stars, np.full(-stars.size % size, stars[0])])
        for b in np.split(stars, stars.size // size):
            data = (
                colors[b],
                colorsErr[b],
                priorIndices[b],
                arMax[b],
                rmag[b],
                curveIndex[b],
                arMap[b],
            )
            out = _starBatch(
                data, logPriorGrid, args, globalParams.computeMrTrue, returnPosteriors, returnMarginals
            )
            # off the device as soon as it is done: holding every batch of a partition on the GPU until the
            # end keeps thousands of buffers alive, which exhausts it on a large partition
            batches.append((b, _toHost(out)))

    chi2min = _collect([(b, out[0]) for b, out in batches], nStars)
    statistics = {
        name: _collect([(b, out[1][name]) for b, out in batches], nStars) for name in batches[0][1][1]
    }
    # the distance modulus is r - (Mr + A_r), and Qr is the posterior of Mr + A_r, so its quantiles carry
    # over directly, the low end of one being the high end of the other
    for name, source in (("lo", "hi"), ("median", "median"), ("hi", "lo")):
        statistics[f"{cc.distance_modulus}_quantile_{name}"] = (
            rmag - statistics[f"{cc.abs_mag_ext_r}_quantile_{source}"]
        )
    # r is measured, not known, and DM = r - Qr, so the distance modulus is less certain than Qr by that
    # error. It is symmetric, so the median does not move and each end moves out in quadrature. On DP2 this
    # is worth a few thousandths of a magnitude for a bright star and about 5 % of the interval at r = 23.
    statistics[f"{cc.distance_modulus}_std"] = statistics[f"{cc.abs_mag_ext_r}_std"]
    rmagErr = magnitudeError(starsData)
    if np.any(rmagErr > 0):
        statistics[f"{cc.distance_modulus}_std"] = np.hypot(statistics[f"{cc.distance_modulus}_std"], rmagErr)
        median = statistics[f"{cc.distance_modulus}_quantile_median"]
        for name, direction in (("lo", -1.0), ("hi", 1.0)):
            half = np.abs(statistics[f"{cc.distance_modulus}_quantile_{name}"] - median)
            statistics[f"{cc.distance_modulus}_quantile_{name}"] = median + direction * np.hypot(
                half, rmagErr
            )
    # a star with no r magnitude has neither a prior map nor a distance modulus, and an answer read off the
    # brightest map would look like any other: it keeps its row, empty, and the flag says why
    noMagnitude = ~np.isfinite(rmag)
    if noMagnitude.any():
        chi2min[noMagnitude] = np.nan
        for value in statistics.values():
            value[noMagnitude] = np.nan
    statistics.update(shapeColumns(statistics, shapeNames(globalParams.computeMrTrue)))
    statistics[cc.quality_flags] = _qualityFlags(statistics, colorsErr, arMax, noMagnitude, globalParams)

    results = BayesResults(chi2min, statistics)
    if returnPosteriors:
        extra = {
            name: _collect([(b, out[2][name]) for b, out in batches], nStars) for name in batches[0][1][2]
        }
        results.priorCube, results.likeCube, results.postCube = extra["prior"], extra["like"], extra["post"]
        results.margpostMr = {k: extra[f"margMr{k}"] for k in range(3)}
        results.margpostFeH = {k: extra[f"margFeH{k}"] for k in range(3)}
        results.margpostAr = {k: extra[f"margAr{k}"] for k in range(3)}
    if returnMarginals:
        names = [name for name in batches[0][1][2] if name.startswith("marginal_")]
        results.marginals = {
            name.removeprefix("marginal_"): _collect([(b, out[2][name]) for b, out in batches], nStars)
            for name in names
        }
        results.marginalGrids = marginalGrids(globalParams)

    estimatesDf = pd.DataFrame(
        {
            cc.object_id: starsData[cc.object_id],
            cc.right_ascension: starsData[cc.right_ascension],
            cc.declination: starsData[cc.declination],
            cc.observed_mag_r: rmag,
            cc.chi_sq_min: chi2min,
            **statistics,
        }
    )
    # in the order and the types the meta declares, so that every partition of a run, and a partition that
    # holds no stars at all, describe themselves the same way
    meta = getEstimatesMeta(globalParams.computeMrTrue)
    return estimatesDf[list(meta.columns)].astype(meta.dtypes.to_dict()), results


def unfittedEstimates(starsData, globalParams, flag):
    """Rows for stars the fit could never be run on, with the flag that says why.

    Only their identity, position and magnitude are known, and the estimates are empty. They are kept because
    a catalog whose star count no longer matches the selection it came from cannot be used to count stars,
    which is most of what these catalogs are for.
    """
    meta = getEstimatesMeta(globalParams.computeMrTrue)
    columns = {name: np.full(len(starsData), np.nan) for name in meta.columns}
    for name in (cc.object_id, cc.right_ascension, cc.declination, cc.observed_mag_r):
        columns[name] = starsData[name].to_numpy()
    # the flags that describe the input rather than the answer are reported for these rows too, so that
    # counting the stars of a run by what was measured of them does not depend on which rows were fitted
    colors = starsData[list(globalParams.fitColors)].to_numpy(dtype=np.float64)
    errors = starsData[[color + "Err" for color in globalParams.fitColors]].to_numpy(dtype=np.float64)
    flags = np.full(len(starsData), flag, dtype=np.int32)
    rmag = starsData[cc.observed_mag_r].to_numpy(dtype=np.float64)
    missing = ~(errors <= MISSING_COLOR_ERR) | ~np.isfinite(colors)
    flags |= _colorFlags(missing)
    flags |= np.where(~np.isfinite(rmag), FLAG_NO_MAGNITUDE, 0)
    columns[cc.quality_flags] = flags
    return pd.DataFrame(columns)[list(meta.columns)].astype(meta.dtypes.to_dict())


def makeBayesPosteriors3d(starsData: npd.NestedFrame, mapCatalog: MapCatalog, globalParams: GlobalParams):
    """Prior, likelihood and posterior cubes for a few stars, each with the prior map of its own sky pixel."""
    maxMapOrder = mapCatalog.hc_structure.pixel_tree.get_max_depth()
    results = []
    for index in range(len(starsData)):
        star = starsData.iloc[[index]]
        ra = star[cc.right_ascension].to_numpy() * u.deg
        dec = star[cc.declination].to_numpy() * u.deg
        mapMoc = MOC.from_lonlat(ra, dec, max_norder=maxMapOrder)
        mapPartitionDf = mapCatalog.search(MOCSearch(mapMoc, fine=False)).compute()
        priorGrid = jnp.array(list(initializePriorGrid(mapPartitionDf, globalParams).values()))
        _, starResults = makeBayesEstimates3d(star, priorGrid, globalParams, returnPosteriors=True)
        results.append(starResults)
    return results


def getColorsAndPriorIndices(catalog, params):
    """Per star: colors and errors, prior map index, the A_r prior limit, r, the dust curve and A_r(map)."""
    colors = catalog[list(params.fitColors)].to_numpy(dtype=np.float64)
    colorsErr = catalog[[color + "Err" for color in params.fitColors]].to_numpy(dtype=np.float64)
    # A colour or an error that is not a number is a colour that was not measured, and it carries no weight:
    # an infinite error, whose weight 1 / err^2 is exactly zero, and a value of zero for that weight to
    # multiply. Passed on as it is, a single one makes every estimate of the star NaN.
    missing = ~np.isfinite(colors) | ~np.isfinite(colorsErr)
    colors = np.where(missing, 0.0, colors)
    colorsErr = np.where(missing, np.inf, colorsErr)
    if params.colorErrFloor > 0:
        colorsErr = np.sqrt(colorsErr**2 + params.colorErrFloor**2)
    priorIndices = np.asarray(getPriorMapIndex(catalog[cc.observed_mag_r]), dtype=np.int32)
    if params.ArMapColumn is None:
        arMap = np.zeros(len(catalog))
        arMax = np.full(len(catalog), np.inf)
    else:
        # a star the dust map has no value for is not bounded by it, as in a run without a map: a limit of
        # NaN leaves no A_r allowed at all, and the posterior empty
        arMap = catalog[params.ArMapColumn].to_numpy(dtype=np.float64)
        mapped = np.isfinite(arMap)
        arMax = np.where(mapped, params.ArPriorScale * arMap + params.ArPriorOffset, np.inf)
        arMap = np.where(mapped, arMap, 0.0)
    rmag = catalog[cc.observed_mag_r].to_numpy(dtype=np.float64)
    if params.ArCurveIndexColumn is None:
        curveIndex = np.zeros(len(catalog), dtype=np.int32)
    else:
        curveIndex = catalog[params.ArCurveIndexColumn].to_numpy(dtype=np.int32)
    return colors, colorsErr, priorIndices, arMax, rmag, curveIndex, arMap


def magnitudeError(catalog):
    """The error on r, where the catalog carries one: the distance modulus is r - Qr, so it belongs there.

    A catalog without the column is answered with zeros, which is what the fit did before it was read: the
    distance modulus then carries only the width of the Qr posterior, as if r were exact.
    """
    name = f"{cc.observed_mag_r}Err"
    if name not in getattr(catalog, "columns", ()):
        return np.zeros(len(catalog))
    error = catalog[name].to_numpy(dtype=np.float64)
    return np.where(np.isfinite(error) & (error > 0), error, 0.0)


def getEstimatesMeta(computeMrTrue: bool = False):
    """Empty frame with the columns and types of the estimates, as lsdb meta."""
    # Qr is computed but not written: it is Mr + A_r, which the distance modulus and r already give
    names = [cc.abs_mag_r, cc.metallicity, cc.extinction_r, cc.distance_modulus] + (
        ["Mr"] if computeMrTrue else []
    )
    quantileCols = [f"{name}_quantile_{q}" for name in names for q in QUANTILE_NAMES]
    stdCols = [f"{name}_std" for name in names]
    shapes = ("nongaussianity", "asymmetry")
    shapeCols = [f"{name}_{shape}" for name in shapeNames(computeMrTrue) for shape in shapes]
    colNames = [
        cc.object_id,
        cc.right_ascension,
        cc.declination,
        cc.observed_mag_r,
        cc.chi_sq_min,
        cc.quality_flags,
        cc.multimodality,
        *sorted(quantileCols + stdCols + shapeCols),
    ]
    # the positions and the magnitude are carried over from the catalog rather than fitted, and float32
    # would round a position by a tenth of an arcsecond
    dtypes = {
        cc.object_id: np.int64,
        cc.quality_flags: np.int32,
        cc.right_ascension: np.float64,
        cc.declination: np.float64,
        cc.observed_mag_r: np.float64,
    }
    meta = npd.NestedFrame.from_dict(
        {col: pd.Series([], dtype=dtypes.get(col, np.float32)) for col in colNames}
    )
    meta.index.name = "_healpix_29"
    return meta


def starPosterior(
    star, logPriorGrid, args, computeMrTrue=False, returnPosteriors=False, returnMarginals=False
):
    """Posterior statistics for one star, and the Qr posterior they are partly read from.

    For locus point i and extinction A the model colors are m_i + A R, so
        chi2(i, A) = sum_c w_c (d_ic - A R_c)^2 = c_i + s (A - A0_i)^2,
    with d = colors - m_i, w = 1 / err^2, s = sum_c w_c R_c^2, A0_i = sum_c w_c d_ic R_c / s and
    c_i = chi2(i, A0_i). The posterior is scaled to 1 at its maximum over the allowed cells, which keeps it
    representable however large chi2 is.
    """
    colors, colorsErr, priorIndex, arMax, rmag, curveIndex, arMap = star
    Ar1d, ArFull, FeH1d, Mr1d = args["Ar1d"], args["ArFull"], args["FeH1d"], args["Mr1d"]
    nFeH, nMr, nAr = FeH1d.size, Mr1d.size, Ar1d.size

    w = 1.0 / colorsErr**2
    R = args["reddVector"]
    d = colors - args["locusColors2d"]
    s = jnp.sum(w * R**2)
    A0 = jnp.where(s > 0, _dot(d, w * R) / jnp.where(s > 0, s, 1.0), 0.0)
    c = _dot(jnp.square(d - A0[:, None] * R), w)
    chi2min = jnp.min(_chi2GridMin(c, s, A0, ArFull, ArFull.size - 1))

    # flat A_r prior between 0 and arMax (no limit for a single fixed A_r)
    allowed = (Ar1d <= arMax) | (ArFull.size == 1)
    logPrior = logPriorGrid[priorIndex]
    if args["ArCurves"] is None:
        Astar, wDust = jnp.zeros_like(A0), jnp.zeros_like(A0)
    else:
        # A 3D dust map adds a second quadratic in A_r: locus point i puts the star at mu = r - MrTrue_i - A,
        # where the map has A*_i, so ln prior = -w_i (A - A*_i)^2 / 2. The chi2 is quadratic in A_r as well,
        # so the two combine into one quadratic and the fit stays a single pass over the (locus, A_r) grid.
        curve = args["ArCurves"][curveIndex] * arMap
        Astar = jnp.interp(args["MrTrueFlat"], (rmag - args["ArCurveMu"] - curve)[::-1], curve[::-1])
        wDust = jnp.where(
            curve[-1] > 0, 1.0 / ((args["ArCurveFrac"] * Astar) ** 2 + args["ArCurveFloor"] ** 2), 0.0
        )
    S = s + wDust
    # S is 0 for a star with no colour measured and no dust curve: nothing then constrains A_r, and the
    # posterior is the prior
    Acomb = jnp.where(S > 0, (s * A0 + wDust * Astar) / jnp.where(S > 0, S, 1.0), 0.0)
    extra = s * wDust / jnp.where(S > 0, S, 1.0) * (A0 - Astar) ** 2
    # That Gaussian is a density in A_r whose width follows A*_i, so it has to be normalised along with it.
    # Dropping the normalisation weighs every locus point as if its A_r were equally well known, which
    # favours the points the map reddens the most, and those are the distant, luminous solutions.
    logDust = 0.5 * jnp.log(jnp.where(wDust > 0, wDust, 1.0))
    # the peak is taken over the A_r grid, not over the real line: without that, a star whose best A_r falls
    # outside the grid underflows everywhere and its quantiles come out as NaN
    logPeak = jnp.max(
        logPrior + logDust - 0.5 * _chi2GridMin(c + extra, S, Acomb, Ar1d, jnp.sum(allowed) - 1)
    )
    u = logPrior + logDust - 0.5 * (c + extra) - logPeak
    # The cells above the A_r limit are left out before the exponential, not multiplied by zero after it: the
    # peak is taken over the allowed cells only, so for a star whose colours want much more extinction than
    # the dust map allows, the posterior above the limit exceeds what float32 can hold, and inf times zero is
    # a NaN that takes every statistic of the star with it (178 unflagged rows of the DP2 run were empty).
    logPost = u[:, None] - 0.5 * S[:, None] * (Ar1d - Acomb[:, None]) ** 2
    post = jnp.exp(jnp.where(allowed, logPost, -jnp.inf))

    # sums over the short trailing axes as products with vectors of ones: several times faster on CPUs
    ones = partial(jnp.ones, dtype=post.dtype)
    postFeHMr = _dot(post, ones(nAr)).reshape(nFeH, nMr)
    post = post.reshape(nFeH, nMr, nAr)
    # Held as an array of its own. Left to the compiler, this sum is fused into what is read from it, and on a
    # GPU that made the standard deviation of A_r alone take 16 of the 26 ms of a batch of 400 DP2 stars.
    postMrAr = jax.lax.optimization_barrier(jnp.sum(post, axis=0))
    margMr = pnorm(jnp.sum(postFeHMr, axis=0), args["dMr"])
    margFeH = pnorm(_dot(postFeHMr, ones(nMr)), args["dFeH"])
    margAr = pnorm(jnp.sum(postMrAr, axis=0), args["dAr"])
    QrWeights = (
        jnp.zeros_like(args["QrGrid"], dtype=post.dtype)
        .at[args["QrIdxIndep"]]
        .add(postMrAr[args["QrColsIndep"]])
        .at[args["QrIdxDep"]]
        .add(post[:, args["QrColsDep"], :])
    )

    statistics = {}
    pdfs = [
        (Mr1d, margMr, cc.abs_mag_r),
        (FeH1d, margFeH, cc.metallicity),
        (Ar1d, margAr, cc.extinction_r),
        (args["QrGrid"], QrWeights, cc.abs_mag_ext_r),
    ]
    if computeMrTrue:
        MrTrueWeights = (
            jnp.zeros_like(args["MrTrueGrid"], dtype=post.dtype).at[args["MrTrueIndices"]].add(postFeHMr)
        )
        pdfs.append((args["MrTrueGrid"], MrTrueWeights, "Mr"))
    for values, pdf, name in pdfs:
        for q, value in zip(QUANTILE_NAMES, getPosteriorQuantiles(values, pdf), strict=True):
            statistics[f"{name}_quantile_{q}"] = value
        # the second moment of the same sampled density. It says something the quantiles do not for a
        # posterior with two branches, where the spread is wide while the 16-84 interval can be narrow.
        statistics[f"{name}_std"] = getStats(values, pdf)[1]

    cubes = {}
    if returnMarginals:
        weights = [(cc.abs_mag_r, margMr), (cc.metallicity, margFeH), (cc.extinction_r, margAr)]
        weights.append((cc.abs_mag_ext_r, QrWeights))
        if computeMrTrue:
            weights.append(("Mr", MrTrueWeights))
        for name, pdf in weights:
            total = jnp.sum(pdf)
            cubes[f"marginal_{name}"] = pdf / jnp.where(total > 0, total, 1.0)
    if returnPosteriors:
        prior = (
            jnp.exp(
                logPrior[:, None] + logDust[:, None] - 0.5 * wDust[:, None] * (Ar1d - Astar[:, None]) ** 2
            )
            * allowed
        ).reshape(nFeH, nMr, nAr)
        like = jnp.exp(-0.5 * (c[:, None] + s * (Ar1d - A0[:, None]) ** 2 - chi2min)).reshape(nFeH, nMr, nAr)
        cubes = {"prior": prior, "like": like, "post": post}
        for k, cube in enumerate((prior, like, post)):
            margs = getMargDistr3D(cube, args["dMr"], args["dFeH"], args["dAr"])
            cubes[f"margMr{k}"], cubes[f"margFeH{k}"], cubes[f"margAr{k}"] = margs
    return chi2min, statistics, cubes, QrWeights


@partial(jax.jit, static_argnames=("computeMrTrue", "returnPosteriors", "returnMarginals"))
def _starBatch(data, logPriorGrid, args, computeMrTrue, returnPosteriors, returnMarginals=False):
    star = partial(
        starPosterior,
        logPriorGrid=logPriorGrid,
        args=args,
        computeMrTrue=computeMrTrue,
        returnPosteriors=returnPosteriors,
        returnMarginals=returnMarginals,
    )
    chi2min, statistics, cubes, QrWeights = jax.vmap(star)(data)
    # Of the distance modulus, which is the Qr posterior turned round: the measure does not depend on which
    # way the axis runs. It is taken before the error on r is folded in, which moves both peaks together, and
    # on the whole batch at once, which is several times faster than star by star (see stats.multimodality).
    # The posterior is smoothed first, so that the comb of the separate [Fe/H] tracks on the giant branch is
    # not counted as modes (see stats.MULTIMODALITY_SMOOTHING).
    smoothed = smoothPdfs(
        QrWeights,
        args["QrSmoothLower"],
        args["QrSmoothUpper"],
        args["QrSmoothKernel"],
        args["QrSmoothGrid"].shape[0],
    )
    statistics[cc.multimodality] = multimodality(args["QrSmoothGrid"], smoothed)
    return chi2min, statistics, cubes


def _dot(a, b):
    """Matrix product in full float precision (on recent GPUs the default for float32 is TF32)."""
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def _chi2GridMin(c, s, A0, grid, kLast):
    """Smallest c + s * (A - A0)^2 over grid[0..kLast] of a uniform grid, for every locus point.

    The function is convex in A, so the minimum is at one of the two grid values around A0.
    """
    if grid.size == 1:
        return c + s * (grid[0] - A0) ** 2
    k = jnp.floor((A0 - grid[0]) / (grid[1] - grid[0])).astype(jnp.int32)
    below = grid[jnp.clip(k, 0, kLast)]
    above = grid[jnp.clip(k + 1, 0, kLast)]
    return c + s * jnp.minimum((below - A0) ** 2, (above - A0) ** 2)


def _logPrior(priorGrid, params):
    """Log prior on the locus, the points that only pad an isochrone to the grid excluded."""
    return jnp.log(jnp.asarray(priorGrid) * params.locusValid)


def _arGridLengths(arMax, Ar1d):
    """Length of the A_r grid each star needs: all values allowed by its prior, the first value above the
    limit (so that the A_r percentiles are interpolated exactly as on the full grid) and one more for the
    float32 rounding of the limit."""
    need = np.minimum(np.searchsorted(Ar1d, arMax, side="right") + 2, Ar1d.size)
    lengths = np.array(sorted({n for n in AR_GRID_LENGTHS if n < Ar1d.size} | {Ar1d.size}))
    return lengths[np.searchsorted(lengths, need)]


def _qualityFlags(statistics, colorsErr, arMax, noMagnitude, globalParams):
    """The fit_flags bits the answer sets, as described by the FLAG_ constants.

    Each is a fact rather than a judgement of quality, and none of it removes a row: a catalog that quietly
    drops what it cannot fit is harder to use than one that says so.
    """
    flags = np.zeros(noMagnitude.size, dtype=np.int32)
    feH = statistics[f"{cc.metallicity}_quantile_median"]
    step = np.diff(globalParams.FeH1d)[0] if globalParams.FeH1d.size > 1 else 0.0
    flags |= np.where(feH <= globalParams.FeH1d[0] + step, FLAG_FEH_LOW_EDGE, 0)
    flags |= np.where(feH >= globalParams.FeH1d[-1] - step, FLAG_FEH_HIGH_EDGE, 0)

    # A_r is bounded by the dust map as well as by the grid, and with a map it is the map that binds: a star
    # pinned against either has an extinction that is a limit, and a distance that goes wrong with it
    # A single A_r held fixed has no edge to be pinned against: every star sits on the one value there is
    if globalParams.Ar1d.size > 1:
        ar = statistics[f"{cc.extinction_r}_quantile_median"]
        limit = np.minimum(arMax, globalParams.Ar1d[-1]) - globalParams.dAr
        flags |= np.where(ar >= limit, FLAG_AR_EDGE, 0)

    # A posterior narrower than this is not a precise answer but a collapsed one: the weight has landed in a
    # single cell of the grid. Measured on the DP2 run against Gaia parallaxes, over unflagged stars with a
    # parallax good to ten per cent, the half-width where this happens is sharp. Above 0.1 mag the answers
    # behave: 0.3 to 5 per cent have [Fe/H] pinned at an end of its grid and the median distance is off by
    # 0.41 to 0.47 mag. Below it they do not: 40 per cent are pinned, and between 0.02 and 0.05 mag the
    # median distance is off by 9.5 magnitudes. That is 1.3 per cent of unflagged stars, and the row says so
    # rather than looking like the most precise answer in the catalog.
    width = 0.5 * (
        statistics[f"{cc.abs_mag_ext_r}_quantile_hi"] - statistics[f"{cc.abs_mag_ext_r}_quantile_lo"]
    )
    flags |= np.where(np.isfinite(width) & (width < COLLAPSED_WIDTH), FLAG_COLLAPSED, 0)

    flags |= _colorFlags(colorsErr > MISSING_COLOR_ERR)
    flags |= np.where(noMagnitude, FLAG_NO_MAGNITUDE, 0)
    return flags


def _colorFlags(missing):
    """The bits for the colours that were not measured: one per colour, and bit 16 if any of them is set."""
    bits = FLAG_COLOR_MISSING_FIRST << np.arange(missing.shape[1], dtype=np.int64)
    flags = (missing * bits).sum(axis=1)
    return np.where(missing.any(axis=1), flags | FLAG_COLOR_MISSING, 0).astype(np.int32)


def shapeColumns(statistics, names):
    """Non-gaussianity and asymmetry of each posterior named, from its quantiles and standard deviation.

    The non-gaussianity is the standard deviation over half the 16-84 % interval: one for a Gaussian, larger
    when the tails or a second peak hold weight the interval does not see. The asymmetry is the length of the
    interval above the median over its length below: one for a symmetric posterior, far from one when a second
    branch sits on one side. Both are infinite where the divisor is zero and the other part is not, and NaN
    where the posterior is a single value or there is no answer.
    """
    out = {}
    for name in names:
        low, median, high = (statistics[f"{name}_quantile_{q}"] for q in QUANTILE_NAMES)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{name}_nongaussianity"] = statistics[f"{name}_std"] / (0.5 * (high - low))
            out[f"{name}_asymmetry"] = (high - median) / (median - low)
    return out


def marginalGrids(globalParams):
    """The grids results.marginals are on, by the same names."""
    grids = {
        cc.abs_mag_r: globalParams.Mr1d,
        cc.metallicity: globalParams.FeH1d,
        cc.extinction_r: globalParams.Ar1d,
        cc.abs_mag_ext_r: globalParams.QrGrid,
    }
    if globalParams.computeMrTrue:
        grids["Mr"] = globalParams.MrTrueGrid
    return grids


def shapeNames(computeMrTrue):
    """The posteriors that get shape columns: the absolute magnitude, [Fe/H], A_r and the distance modulus."""
    return ["Mr" if computeMrTrue else cc.abs_mag_r, cc.metallicity, cc.extinction_r, cc.distance_modulus]


def _batchLimit(globalParams, nAr, batchBytes=None):
    """How many stars of this A_r grid length fit a batch into the memory budget."""
    cells = BATCH_BYTES_PER_CELL * globalParams.FeH1d.size * globalParams.Mr1d.size * nAr
    return max(1, int((BATCH_BYTES if batchBytes is None else batchBytes) // cells))


def _toHost(out):
    """A batch result as plain arrays, releasing the device buffers it was computed into.

    All of them in one transfer: copied one at a time, each waits on the device by itself, and with the 25 or
    so arrays of a batch that took a sixth of the time of a run.
    """
    return jax.device_get(out)


def _collect(parts, nStars):
    """Assemble per-batch results into arrays over all stars (padded entries repeat a real star)."""
    first = np.asarray(parts[0][1])
    out = np.empty((nStars,) + first.shape[1:], dtype=first.dtype)
    for b, values in parts:
        out[b] = np.asarray(values)
    return out
