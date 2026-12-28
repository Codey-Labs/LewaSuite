--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Pretrained
--
-- Registry + loader for pretrained weight packs.
--
-- Two pack formats share this registry:
--   1. Plain data: kind + numeric config + flat F32 float tables +
--      FNV-1a hash (the original toy packs).
--   2. Compact trained packs: kind + numeric config + per-row int8
--      quantized payload in base64 chunks + FNV-1a hash of the raw
--      payload bytes. The pack module joins its child chunk modules
--      (`chunks = { ... }`) and lists every stored tensor in
--      `tensors = { { name, shape }, ... }`. Loading decodes the
--      payload in bulk and writes F32 values straight into the
--      tensor storage spans, so a 10M model loads in seconds.
--
-- Packs ship as ModuleScripts inside a folder (default
-- Models.PretrainedPacks) so loading works fully offline; custom
-- packs register in-memory or via SetPretrainedFolder. Load always
-- builds a FRESH model (specs are memoized, instances never shared)
-- and fails loudly on hash mismatch.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local Enums = Types.Enums
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local ModuleBase = require(script.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
type StorageSpan = { buffer: buffer, offset: number, length: number }
type RawStorage = { GetSpans: (self: RawStorage, offset: number, length: number) -> { StorageSpan } }
type TensorInternals = Tensor & { _storageHandle: { storage: RawStorage, _hver: number }, _version: number }
local NanoGPTMod = require(script.Parent.Language.NanoGPT)
local BertMod = require(script.Parent.Language.Bert)
local LstmLmMod = require(script.Parent.Language.LstmLm)
local ViTMod = require(script.Parent.Vision.ViT)
local CNNMod = require(script.Parent.Vision.SimpleCNN)
local ConvAEMod = require(script.Parent.Vision.ConvAutoencoder)

local Pretrained = {}

export type PackTensors = { [string]: { shape: {number}, data: {number} } }

export type BinTensor = { name: string, shape: {number} }

export type PackSpec = {
    kind: string,
    config: { [string]: number },
    weights: PackTensors?,
    hash: string,
    description: string?,
    -- Compact format (task pretrained-zoo): per-row int8 payload.
    quant: string?,
    tensors: { BinTensor }?,
    chunks: { string }?,
}

local _folder: Instance? = nil
local _registry: { [string]: PackSpec } = {}
local _specCache: { [string]: PackSpec } = {}

local function defaultFolder(): Instance
    local f = script.Parent:FindFirstChild("PretrainedPacks")
    assert(f ~= nil, "Pretrained: default PretrainedPacks folder missing")
    return f
end

local function activeFolder(): Instance
    if _folder ~= nil then return _folder end
    return defaultFolder()
end

local function cfgNum(cfg: { [string]: number }, key: string, default: number?): number
    local v = cfg[key]
    if v == nil then
        assert(default ~= nil, "Pretrained: config missing '" .. key .. "'")
        return default :: number
    end
    return v
end

local function construct(kind: string, cfg: { [string]: number }): Module
    if kind == "nanogpt" then
        return NanoGPTMod.new(
            cfgNum(cfg, "vocab_size"), cfgNum(cfg, "block_size"),
            cfgNum(cfg, "n_layer"), cfgNum(cfg, "n_head"), cfgNum(cfg, "n_embd"),
            cfgNum(cfg, "dropout", 0), cfgNum(cfg, "bias", 0) == 1)
    elseif kind == "bert" then
        return BertMod.new(
            cfgNum(cfg, "vocab_size"), cfgNum(cfg, "block_size"),
            cfgNum(cfg, "n_layer"), cfgNum(cfg, "n_head"), cfgNum(cfg, "n_embd"),
            cfgNum(cfg, "dropout", 0), cfgNum(cfg, "bias", 0) == 1)
    elseif kind == "lstmlm" then
        return LstmLmMod.new(
            cfgNum(cfg, "vocab_size"), cfgNum(cfg, "n_embd"), cfgNum(cfg, "n_hidden"),
            cfgNum(cfg, "n_layer", 1), cfgNum(cfg, "dropout", 0))
    elseif kind == "vit" then
        return ViTMod.new(
            cfgNum(cfg, "img_size"), cfgNum(cfg, "patch_size"), cfgNum(cfg, "in_chans"),
            cfgNum(cfg, "num_classes"), cfgNum(cfg, "embed_dim"), cfgNum(cfg, "depth"),
            cfgNum(cfg, "nhead"), cfgNum(cfg, "mlp_dim"), cfgNum(cfg, "dropout", 0))
    elseif kind == "simplecnn" then
        return CNNMod.new(
            cfgNum(cfg, "in_chans"), cfgNum(cfg, "img_size"), cfgNum(cfg, "num_classes"),
            cfgNum(cfg, "hidden", 64))
    elseif kind == "convae" then
        return ConvAEMod.new(
            cfgNum(cfg, "in_chans"), cfgNum(cfg, "img_size"),
            cfgNum(cfg, "width1", 8), cfgNum(cfg, "width2", 16))
    else
        error("Pretrained: unknown kind '" .. tostring(kind) .. "'")
    end
end

local function fnv1aHex(s: string): string
    local h = 2166136261
    for i = 1, #s do
        h = bit32.bxor(h, string.byte(s, i))
        h = (h * 16777619) % 4294967296
    end
    return string.format("%08x", h)
end

function Pretrained.HashStateDict(named: { [string]: Tensor }): string
    local names: {string} = {}
    for k in pairs(named) do table.insert(names, k) end
    table.sort(names)
    local parts: {string} = {}
    for _, k in ipairs(names) do
        local t = named[k]
        assert(t.dtype == Enums.DType.Float32, "Pretrained hash needs F32 params, '" .. k .. "' is " .. tostring(t.dtype))
        parts[#parts + 1] = k .. ":" .. table.concat(t.shape, ",") .. ":"
        local vals: {number} = t:to_table()
        for i = 1, #vals do
            assert(typeof(vals[i]) == "number", "Pretrained hash hit non-numeric cell")
            parts[#parts + 1] = string.format("%.9g", vals[i]) .. ","
        end
        parts[#parts + 1] = ";"
    end
    return "fnv1a:" .. fnv1aHex(table.concat(parts))
end

function Pretrained.HashOf(model: Module): string
    return Pretrained.HashStateDict(model:state_dict())
end

function Pretrained.Verify(model: Module, expectedHash: string): boolean
    return Pretrained.HashOf(model) == expectedHash
end

function Pretrained.SaveSpec(model: Module, kind: string, config: { [string]: number }, description: string?): PackSpec
    assert(kind == "nanogpt" or kind == "bert" or kind == "lstmlm" or kind == "vit" or kind == "simplecnn" or kind == "convae", "Pretrained: unknown kind '" .. tostring(kind) .. "'")
    local named = model:state_dict()
    local weights: PackTensors = {}
    for k, t in pairs(named) do
        assert(t.dtype == Enums.DType.Float32, "Pretrained packs are F32-only, '" .. k .. "' is " .. tostring(t.dtype))
        weights[k] = { shape = table.clone(t.shape), data = t:to_table() :: {number} }
    end
    local spec: PackSpec = {
        kind = kind,
        config = table.clone(config),
        weights = weights,
        hash = "",
        description = description,
    }
    spec.hash = Pretrained.HashStateDict(named)
    return spec
end

local function validateSpec(name: string, spec: PackSpec): PackSpec
    assert(type(spec) == "table", "Pretrained: pack '" .. name .. "' must be a table")
    assert(type(spec.kind) == "string" and type(spec.config) == "table" and type(spec.hash) == "string",
        "Pretrained: pack '" .. name .. "' missing kind/config/hash")
    local hasWeights = type(spec.weights) == "table"
    local hasChunks = type(spec.chunks) == "table" and type(spec.tensors) == "table"
    assert(hasWeights or hasChunks,
        "Pretrained: pack '" .. name .. "' needs weights or quantized chunks/tensors")
    return spec
end

local function resolveSpec(name: string): PackSpec
    local hit = _specCache[name]
    if hit ~= nil then return hit end
    local reg = _registry[name]
    if reg ~= nil then
        _specCache[name] = reg
        return reg
    end
    local node = activeFolder():FindFirstChild(name)
    assert(node ~= nil and node.ClassName == "ModuleScript", "Pretrained: unknown pack '" .. name .. "'")
    local spec = validateSpec(name, require(node :: ModuleScript) :: PackSpec)
    _specCache[name] = spec
    return spec
end

local function fillRowMajor(t: Tensor, data: {number}): ()
    assert(#data == t.numel, "Pretrained: data length mismatch")
    local shape = t.shape
    local strides: {number} = {}
    local s = 1
    for d = #shape, 1, -1 do strides[d] = s s *= shape[d] end
    for li = 0, #data - 1 do
        local idx: {number} = {}
        local r = li
        for d = 1, #shape do
            local c = math.floor(r / strides[d])
            r -= c * strides[d]
            idx[d] = c + 1
        end
        t:set_(idx, data[li + 1])
        if li % 65536 == 0 and li > 0 and coroutine.isyieldable() then task.wait() end
    end
end

-- Base64 -> buffer. Standard alphabet with '=' padding.
local B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
local B64_LUT: { [number]: number } = {}
for i = 1, 64 do B64_LUT[string.byte(B64_CHARS, i)] = i - 1 end
B64_LUT[61] = 0 -- '='

local function b64Decode(s: string): buffer
    local n = #s
    local pad = 0
    if n >= 1 and string.byte(s, n) == 61 then pad += 1 end
    if n >= 2 and string.byte(s, n - 1) == 61 then pad += 1 end
    local outLen = (n // 4) * 3 - pad
    local out = buffer.create(outLen)
    local quads = n // 4
    local fullQuads = outLen // 3
    local lut = B64_LUT
    local o = 0
    -- Task 174hi: one writeu32 per quad except the last full quad. Its spare
    -- fourth byte lands on the next quad's first byte, which is overwritten
    -- immediately; the last quad and the padded tail use byte writes.
    local fastQuads = fullQuads - 1
    for q = 0, fastQuads - 1 do
        local i = q * 4 + 1
        local a, b, c, d = string.byte(s, i, i + 3)
        local v = (lut[a] or 0) * 262144 + (lut[b] or 0) * 4096 + (lut[c] or 0) * 64 + (lut[d] or 0)
        local b0 = v // 65536
        local b1 = (v // 256) % 256
        local b2 = v % 256
        buffer.writeu32(out, o, b0 + b1 * 256 + b2 * 65536)
        o += 3
    end
    if fullQuads > 0 then
        local q = fullQuads - 1
        local i = q * 4 + 1
        local a, b, c, d = string.byte(s, i, i + 3)
        local v = (lut[a] or 0) * 262144 + (lut[b] or 0) * 4096 + (lut[c] or 0) * 64 + (lut[d] or 0)
        buffer.writeu8(out, o, (v // 65536) % 256)
        buffer.writeu8(out, o + 1, (v // 256) % 256)
        buffer.writeu8(out, o + 2, v % 256)
        o += 3
    end
    for q = fullQuads, quads - 1 do
        local i = q * 4 + 1
        local a, b, c, d = string.byte(s, i, i + 3)
        local v = (lut[a] or 0) * 262144 + (lut[b] or 0) * 4096 + (lut[c] or 0) * 64 + (lut[d] or 0)
        if o < outLen then buffer.writeu8(out, o, (v // 65536) % 256); o += 1 end
        if o < outLen then buffer.writeu8(out, o, (v // 256) % 256); o += 1 end
    end
    return out
end

-- Task 174hj: internal test seam for the decoder edge pins; not public API.
function Pretrained._DecodeBase64ForTest(s: string): buffer
    return b64Decode(s)
end

-- Exact 32-bit multiply for the FNV prime: h * 16777619 loses low bits in a
-- double (the product reaches 2^56), so split h into 16-bit halves first.
local FNV_PRIME = 16777619
local function fnvStep(h: number, v: number): number
    h = bit32.bxor(h, v)
    local lo = h % 65536
    local hi = (h - lo) / 65536
    local low = (lo * FNV_PRIME) % 4294967296
    local high = ((hi * FNV_PRIME) % 65536) * 65536
    return (low + high) % 4294967296
end

-- Hash 4 bytes at a time. Same FNV-1a state over the little-endian u32 words,
-- then the trailing bytes; about 4x fewer loop steps than one byte at a time.
local function fnv1a32Buffer(buf: buffer, len: number): string
    local h = 2166136261
    local words = len // 4
    for j = 0, words - 1 do
        h = fnvStep(h, buffer.readu32(buf, j * 4))
    end
    for j = words * 4, len - 1 do
        h = fnvStep(h, buffer.readu8(buf, j))
    end
    return string.format("fnv1a32:%08x", h)
end

local function shapeText(shape: {number}): string
    return table.concat(shape, "x")
end

-- Decode a compact int8rows payload into the fresh model's F32 storage.
-- Payload order: for each tensor in spec.tensors: rows F32 scales (little
-- endian), then numel signed int8 values in row-major order. Each row of
-- a tensor (dim 1; 1-D tensors are one row) shares one scale.
local function loadQuantized(name: string, spec: PackSpec, model: Module): ()
    assert(spec.quant == "int8rows", "Pretrained: unsupported quant '" .. tostring(spec.quant) .. "'")
    local tensors = spec.tensors :: { BinTensor }
    local chunks = spec.chunks :: { string }
    local b64 = table.concat(chunks, "")
    local payload = b64Decode(b64)
    local pLen = buffer.len(payload)
    local actual = fnv1a32Buffer(payload, pLen)
    assert(actual == spec.hash, "Pretrained: hash mismatch for '" .. name .. "' (pack tampered?)")
    local named = model:state_dict()
    local nameToTensor: { [string]: Tensor } = {}
    local uniqueNames: { Tensor } = {}
    local counted: { [Tensor]: boolean } = {}
    for k, t in pairs(named) do
        nameToTensor[k] = t
        if not counted[t] then
            counted[t] = true
            table.insert(uniqueNames, t)
        end
    end
    assert(#tensors == #uniqueNames,
        string.format("Pretrained: pack '%s' lists %d tensors but the model has %d", name, #tensors, #uniqueNames))
    local seen: { [Tensor]: boolean } = {}
    local pos = 0
    for _, entry in ipairs(tensors) do
        local dst = nameToTensor[entry.name]
        assert(dst ~= nil, "Pretrained: pack '" .. name .. "' has unknown parameter '" .. entry.name .. "'")
        assert(not seen[dst], "Pretrained: pack '" .. name .. "' repeats parameter '" .. entry.name .. "'")
        seen[dst] = true
        assert(shapeText(entry.shape) == shapeText(dst.shape),
            string.format("Pretrained: shape mismatch on '%s' (pack [%s], model [%s])", entry.name, shapeText(entry.shape), shapeText(dst.shape)))
        assert(dst.dtype == Enums.DType.Float32, "Pretrained: compact packs load F32 models only")
        local numel = dst.numel
        local shape = dst.shape
        local rows = if #shape <= 1 then 1 else shape[1]
        local rowLen = numel // rows
        -- read scales
        local scales = table.create(rows)
        for r = 1, rows do
            scales[r] = buffer.readf32(payload, pos)
            pos += 4
        end
        local dataStart = pos
        pos += numel
        assert(pos <= pLen, "Pretrained: payload is short for '" .. name .. "' at '" .. entry.name .. "'")
        local storage = (dst :: TensorInternals)._storageHandle.storage
        local byteSize = numel * 4
        local spans = storage:GetSpans(0, byteSize)
        local si = 1
        local sp = spans[1]
        local sbuf, soff, srem = sp.buffer, sp.offset, sp.length
        local di = dataStart
        for r = 1, rows do
            local sc = scales[r]
            local left = rowLen
            while left > 0 do
                if srem < 4 then
                    si += 1
                    local nxt = spans[si]
                    sbuf, soff, srem = nxt.buffer, nxt.offset, nxt.length
                end
                local take = math.min(left, srem // 4)
                for _ = 1, take do
                    buffer.writef32(sbuf, soff, buffer.readi8(payload, di) * sc)
                    di += 1
                    soff += 4
                end
                srem -= take * 4
                left -= take
            end
        end
        ;(dst :: TensorInternals)._version += 1
        local h = (dst :: TensorInternals)._storageHandle
        if h ~= nil then h._hver += 1 end
    end
    assert(pos == pLen, string.format("Pretrained: payload has %d trailing byte(s) in '%s'", pLen - pos, name))
end

function Pretrained.Load(name: string): Module
    local spec = resolveSpec(name)
    -- Every parameter is overwritten below, so skip the constructors' random
    -- init while building the model. Public constructors keep their normal init.
    local prevSkip = ModuleBase.BeginSkipInit()
    local ok, built = pcall(construct, spec.kind, spec.config)
    ModuleBase.EndSkipInit(prevSkip)
    if not ok then error(built, 0) end
    local model = built :: Module
    if type(spec.weights) == "table" then
        local named = model:state_dict()
        local incoming: { [string]: Tensor } = {}
        for k, w in pairs(spec.weights) do
            local dst = named[k]
            assert(dst ~= nil, "Pretrained: pack '" .. name .. "' has unknown parameter '" .. k .. "'")
            assert(#w.shape == #dst.shape, "Pretrained: shape rank mismatch on '" .. k .. "'")
            for i = 1, #w.shape do
                assert(w.shape[i] == dst.shape[i], "Pretrained: shape mismatch on '" .. k .. "'")
            end
            local t = TensorMod.new(w.shape)
            fillRowMajor(t, w.data)
            incoming[k] = t
        end
        model:load_state_dict(incoming)
        local actual = Pretrained.HashStateDict(model:state_dict())
        assert(actual == spec.hash, "Pretrained: hash mismatch for '" .. name .. "' (pack tampered?)")
    else
        loadQuantized(name, spec, model)
    end
    return model
end

function Pretrained.Spec(name: string): PackSpec
    return resolveSpec(name)
end

function Pretrained.List(): {string}
    local seen: { [string]: boolean } = {}
    local out: {string} = {}
    for _, c in ipairs(activeFolder():GetChildren()) do
        if c.ClassName == "ModuleScript" and not seen[c.Name] then
            seen[c.Name] = true
            table.insert(out, c.Name)
        end
    end
    for k in pairs(_registry) do
        if not seen[k] then
            seen[k] = true
            table.insert(out, k)
        end
    end
    table.sort(out)
    return out
end

function Pretrained.Register(name: string, spec: PackSpec): ()
    assert(type(name) == "string" and #name > 0, "Pretrained: bad pack name")
    _registry[name] = validateSpec(name, spec)
    _specCache[name] = nil
end

function Pretrained.Unregister(name: string): ()
    _registry[name] = nil
    _specCache[name] = nil
end

function Pretrained.SetPretrainedFolder(folder: Instance?): ()
    if folder ~= nil then
        assert(typeof(folder) == "Instance", "Pretrained: folder must be an Instance")
    end
    _folder = folder
    _specCache = {}
end

function Pretrained.Clear(): ()
    _specCache = {}
end

return Pretrained
