--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Data.Synthetic
--
-- Deterministic toy dataset factories (seeded xorshift RNG, no global
-- state): Gaussian blobs for classifiers, shifted random sequences
-- for causal LM, quadrant-block images for conv nets. Demo-scale:
-- values are written with plain set_ loops.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local RNG = require(script.Parent.Parent.Random.RNG)
local TensorDataset = require(script.Parent.TensorDataset)

local Synthetic = {}

local function yieldTick(li: number): ()
    if li % 65536 == 0 and coroutine.isyieldable() then task.wait() end
end

function Synthetic.Blobs(n: number, dim: number?, classes: number?, std: number?, seed: number?): TensorDataset.TensorDataset
    assert(n >= 1 and n % 1 == 0, "Synthetic.Blobs n must be a positive integer")
    local d = dim or 2
    assert(d >= 1 and d % 1 == 0, "Synthetic.Blobs dim must be a positive integer")
    local c = classes or 2
    assert(c >= 1 and c % 1 == 0, "Synthetic.Blobs classes must be a positive integer")
    local s = std or 0.5
    assert(s > 0, "Synthetic.Blobs std must be positive")
    local rng = RNG.new(seed or 0)
    local centers: {{number}} = {}
    for k = 1, c do
        centers[k] = {}
        for j = 1, d do centers[k][j] = rng:normal() * 3 end
    end
    local x = TensorMod.new({n, d})
    local y = TensorMod.new({n}, {dtype = Types.Enums.DType.Int64})
    for i = 1, n do
        local label = rng:randint(1, c + 1)
        y:set_({i}, label)
        for j = 1, d do
            x:set_({i, j}, centers[label][j] + rng:normal() * s)
        end
        yieldTick(i)
    end
    return TensorDataset.new(x, y)
end

function Synthetic.NextToken(n: number, vocab: number, seqLen: number, seed: number?): TensorDataset.TensorDataset
    assert(n >= 1 and n % 1 == 0, "Synthetic.NextToken n must be a positive integer")
    assert(vocab >= 1 and vocab % 1 == 0, "Synthetic.NextToken vocab must be a positive integer")
    assert(seqLen >= 1 and seqLen % 1 == 0, "Synthetic.NextToken seqLen must be a positive integer")
    -- Split dtypes follow consumer contracts: inputs are F32 because
    -- Embedding reads ids via get (integer-dtype cells come back as
    -- word tables), while targets are Int64 because gather-based
    -- cross_entropy requires integer indices.
    local rng = RNG.new(seed or 0)
    local x = TensorMod.new({n, seqLen})
    local y = TensorMod.new({n, seqLen}, {dtype = Types.Enums.DType.Int64})
    for i = 1, n do
        local first = 0
        for t = 1, seqLen do
            local tok = rng:randint(1, vocab + 1)
            if t == 1 then first = tok end
            x:set_({i, t}, tok)
            if t > 1 then y:set_({i, t - 1}, tok) end
        end
        y:set_({i, seqLen}, first)
        yieldTick(i)
    end
    return TensorDataset.new(x, y)
end

function Synthetic.QuadImages(n: number, imgSize: number?, seed: number?): TensorDataset.TensorDataset
    assert(n >= 1 and n % 1 == 0, "Synthetic.QuadImages n must be a positive integer")
    local h = imgSize or 8
    assert(h >= 4 and h % 1 == 0, "Synthetic.QuadImages imgSize must be an integer >= 4")
    local rng = RNG.new(seed or 0)
    local x = TensorMod.new({n, 1, h, h})
    local y = TensorMod.new({n}, {dtype = Types.Enums.DType.Int64})
    local half = h // 2
    local blk = math.max(1, h // 4)
    for i = 1, n do
        local label = rng:randint(1, 5)
        y:set_({i}, label)
        local r0 = if label <= 2 then 1 else half + 1
        local c0 = if label % 2 == 1 then 1 else half + 1
        for r = 1, h do
            for cc = 1, h do
                local bright = if r >= r0 and r < r0 + blk and cc >= c0 and cc < c0 + blk then 1.0 else 0.0
                x:set_({i, 1, r, cc}, bright + rng:uniform() * 0.4)
            end
        end
        yieldTick(i)
    end
    return TensorDataset.new(x, y)
end

return Synthetic
