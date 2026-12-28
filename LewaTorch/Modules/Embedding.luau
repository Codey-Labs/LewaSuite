--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Embedding
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module

local Embedding = {}
Embedding.__index = Embedding
setmetatable(Embedding, {__index = ModuleBase})

type IndexCache = {
    src: Tensor,
    version: number,
    hver: number?,
    n: number,
    flat: Tensor,
}

export type Embedding = typeof(setmetatable({} :: {
    num_embeddings: number,
    embedding_dim: number,
    weight: Tensor,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
    _idxCache: IndexCache?,
}, Embedding)) & Module

function Embedding.new(num_embeddings: number, embedding_dim: number, rng: (() -> number)?): Embedding
    assert(type(num_embeddings) == "number" and num_embeddings == num_embeddings and num_embeddings > 0 and num_embeddings % 1 == 0,
        "num_embeddings must be a positive integer, got " .. tostring(num_embeddings))
    assert(type(embedding_dim) == "number" and embedding_dim == embedding_dim and embedding_dim > 0 and embedding_dim % 1 == 0,
        "embedding_dim must be a positive integer, got " .. tostring(embedding_dim))
    -- Task 382: an optional rng makes construction independent of the shared math.random stream.
    rng = ModuleBase.ValidateRng(rng, "Embedding")
    local rand = rng or math.random
    local self: Embedding = setmetatable(ModuleBase.new("Embedding"), Embedding) :: Embedding
    self.num_embeddings = num_embeddings
    self.embedding_dim = embedding_dim
    local weight = require(script.Parent.Parent.Core.Tensor.Tensor).new({num_embeddings, embedding_dim})
    -- Normal(0,1) init
    if not ModuleBase._skipInit then
        for i=1,num_embeddings do
            for j=1,embedding_dim do
                local v = math.sqrt(-2 * math.log(rand())) * math.cos(2 * math.pi * rand())
                weight:set_({i, j}, v * 0.1)
            end
        end
    end
    weight.requires_grad = true
    self:register_parameter("weight", weight)
    return self
end

function Embedding:forward(input: Tensor): Tensor
    -- Task 155: route through index_select instead of a per-element set_ loop.
    -- The old loop returned a tensor with no autograd at all (_op nil, no
    -- _children), so embedding weights never received a gradient at all --
    -- repeated indices or not. index_select's backward already accumulates
    -- duplicates, so the repeat case is covered by the same path.
    if typeof(input) ~= "table" or input.shape == nil then
        error("Embedding:forward expects a Tensor input, got " .. typeof(input), 2)
    end
    assert(input.ndim == 1 or input.ndim == 2, "Embedding:forward only supports 1D or 2D input, got ndim " .. input.ndim)
    local weight: Tensor = self._parameters["weight"]
    if typeof(weight) ~= "table" or weight.shape == nil or #weight.shape ~= 2
        or weight.shape[1] ~= self.num_embeddings or weight.shape[2] ~= self.embedding_dim then
        local got = if typeof(weight) == "table" and weight.shape ~= nil
            then "{" .. table.concat(weight.shape, ", ") .. "}"
            else typeof(weight)
        error(string.format("Embedding: weight shape mismatch of %s, expected {%d, %d}", got, self.num_embeddings, self.embedding_dim), 2)
    end
    local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
    local Enums = require(script.Parent.Parent.Types).Enums
    local n = input.numel
    -- Task 201: the Int64 conversion is identity+version cached. A tensor that has
    -- not been mutated since the last forward reuses the previous flat index, so a
    -- repeated forward over the same token ids does no conversion and no validation.
    -- `input._version` is bumped by every in-place write, so a mutated input
    -- revalidates instead of silently reusing a stale conversion. An input that is
    -- already Int64 is used directly (no allocation) when it can be viewed flat.
    local cache = rawget(self, "_idxCache") :: IndexCache?
    local batch = (input.ndim == 2) and input.shape[1] or nil
    local seq = (input.ndim == 2) and input.shape[2] or nil
    local flat: Tensor? = nil
    -- A write through a VIEW does not bump this tensor's _version (verified: 2 -> 2),
    -- but it does bump the shared storage handle's _hver (verified: 1 -> 2). Keying on
    -- _version alone would silently reuse a stale index after a view mutation, so both
    -- are part of the key.
    type HandleWithVersion = Types.StorageHandle & { _hver: number? }
    local handleVer = if input._storageHandle ~= nil then (input._storageHandle :: HandleWithVersion)._hver else nil
    if rawget(_G, "__lewaTorchEmbeddingNoCache") ~= true and cache ~= nil and rawequal(cache.src, input)
        and cache.version == input._version and cache.hver == handleVer and cache.n == n then
        flat = cache.flat
        rawset(_G, "__lewaTorchEmbeddingCacheHits", (rawget(_G, "__lewaTorchEmbeddingCacheHits") or 0) + 1)
    else
        local direct = input.dtype == Enums.DType.Int64 and rawget(_G, "__lewaTorchEmbeddingNoDirect") ~= true
        local copied = true
        if direct then
            local okR, r = pcall(function()
                if input.ndim == 1 then
                    return input
                end
                return input:reshape({ n })
            end)
            if okR and r ~= nil and r.numel == n then
                flat = r
                copied = false
            end
        end
        if flat == nil then
            flat = TensorMod.new({ n }, { dtype = Enums.DType.Int64 })
            copied = true
        end
        if input.ndim == 1 then
            for i = 1, n do
                local v = input:get({ i })
                assert(v == math.floor(v) and v >= 1 and v <= self.num_embeddings, string.format("Embedding index out of range: got %s, but token ids must be integers in 1..%d", tostring(v), self.num_embeddings))
                if copied then
                    flat:set_({ i }, v)
                end
            end
        else
            for i = 1, batch do
                for k = 1, seq do
                    local v = input:get({ i, k })
                    assert(v == math.floor(v) and v >= 1 and v <= self.num_embeddings, string.format("Embedding index out of range: got %s, but token ids must be integers in 1..%d", tostring(v), self.num_embeddings))
                    if copied then
                        flat:set_({ (i - 1) * seq + k }, v)
                    end
                end
            end
        end
        self._idxCache = { src = input, version = input._version, hver = handleVer, n = n, flat = flat :: Tensor }
    end
    local flatT: Tensor = flat :: Tensor
    if input.ndim == 1 then
        return weight:index_select(1, flatT)
    end
    return weight:index_select(1, flatT):reshape({ batch, seq, self.embedding_dim })end
Embedding.__call = ModuleBase.__call

return Embedding
