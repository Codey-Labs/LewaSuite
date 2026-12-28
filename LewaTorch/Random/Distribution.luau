--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Random.Distribution
--////////////////////////////////////////////////////////////////////
type RNGLike = {
    uniform: (self: RNGLike) -> number,
    normal: (self: RNGLike) -> number,
}

local Distribution = {}
function Distribution.Uniform(rng: RNGLike, from: number, to: number): number
    return from + rng:uniform() * (to - from)
end
function Distribution.Normal(rng: RNGLike, mean: number, std: number): number
    return mean + std * rng:normal()
end
function Distribution.Bernoulli(rng: RNGLike, p: number): number
    assert(p >= 0 and p <= 1, "Bernoulli p must be in [0, 1]")
    return if rng:uniform() < p then 1 else 0
end
function Distribution.Exponential(rng: RNGLike, rate: number): number
    assert(rate > 0, "Exponential rate must be > 0")
    local u = math.max(rng:uniform(), 1e-7)
    return -math.log(u) / rate
end
return Distribution