--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.MultiheadAttention
--
-- Batched multi-head self-attention over 3D [B, T, E] inputs.
-- Q/K/V/out projections are Modules.Linear applied via Linear3d
-- (flatten/apply/unflatten). Heads are folded into the batch dim
-- and attended with 3D bmm (Tensor matmul is 2D-only), with an
-- optional causal mask over the TxT scores.
-- Dropout is intentionally left to the caller: parent layers own
-- Dropout modules so train/eval semantics stay in one place.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Activations = require(script.Parent.Parent.NN.Activations)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local Linear = require(script.Parent.Linear)
local Linear3d = require(script.Parent.Linear3d)
local Einsum = require(script.Parent.Parent.NN.Einsum)

local MultiheadAttention = {}
MultiheadAttention.__index = MultiheadAttention
setmetatable(MultiheadAttention, {__index = ModuleBase})

export type KVCache = {
    len: number,
    maxLen: number,
    k: Tensor,
    v: Tensor,
}

export type MultiheadAttention = typeof(setmetatable({} :: {
    embed_dim: number,
    num_heads: number,
    head_dim: number,
    causal: boolean,
    q_proj: Linear.Linear,
    k_proj: Linear.Linear,
    v_proj: Linear.Linear,
    out_proj: Linear.Linear,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  MultiheadAttention)) & Module

function MultiheadAttention.new(embed_dim: number, num_heads: number, causal: boolean?, useBias: boolean?, rng: (() -> number)?): MultiheadAttention
    assert(type(embed_dim) == "number" and embed_dim >= 1 and embed_dim % 1 == 0, "MultiheadAttention embed_dim must be a positive integer, got " .. tostring(embed_dim))
    assert(type(num_heads) == "number" and num_heads >= 1 and num_heads % 1 == 0, "MultiheadAttention num_heads must be a positive integer, got " .. tostring(num_heads))
    assert(embed_dim % num_heads == 0, "MultiheadAttention embed_dim must split evenly across num_heads")
    if causal ~= nil then assert(type(causal) == "boolean", "MultiheadAttention causal must be a boolean, got " .. type(causal)) end
    if useBias ~= nil then assert(type(useBias) == "boolean", "MultiheadAttention useBias must be a boolean, got " .. type(useBias)) end
    rng = ModuleBase.ValidateRng(rng, "MultiheadAttention")
    local self: MultiheadAttention = setmetatable(ModuleBase.new("MultiheadAttention"), MultiheadAttention) :: MultiheadAttention
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.causal = causal == true
    local bias = useBias
    if bias == nil then bias = true end
    self:register_module("q_proj", Linear.new(embed_dim, embed_dim, bias, rng))
    self:register_module("k_proj", Linear.new(embed_dim, embed_dim, bias, rng))
    self:register_module("v_proj", Linear.new(embed_dim, embed_dim, bias, rng))
    self:register_module("out_proj", Linear.new(embed_dim, embed_dim, bias, rng))
    return self
end

function MultiheadAttention:forward(input: Tensor, cache: KVCache?): Tensor
    local s = self :: MultiheadAttention
    local E = s.embed_dim
    local H = s.num_heads
    local D = s.head_dim
    if type(input) ~= "table" or input.shape == nil then
        error("MultiheadAttention: input must be a Tensor, got " .. type(input), 2)
    end
    assert(input.ndim == 3, "MultiheadAttention needs 3D [B,T,E] input, got ndim " .. tostring(input.ndim))
    local B = input.shape[1]
    local T = input.shape[2]
    assert(input.shape[3] == E, "MultiheadAttention embed mismatch")
    local qProj = s.q_proj
    local kProj = s.k_proj
    local vProj = s.v_proj
    local outProj = s.out_proj
    local q32 = Linear3d.Apply(qProj, input):reshape({B, T, H, D}):transpose(2, 3):reshape({B * H, T, D})
    local k32 = Linear3d.Apply(kProj, input):reshape({B, T, H, D}):transpose(2, 3):reshape({B * H, T, D})
    local v32 = Linear3d.Apply(vProj, input):reshape({B, T, H, D}):transpose(2, 3):reshape({B * H, T, D})
    -- Task 363: an optional K/V cache. The prefix keys/values are kept in preallocated
    -- [B*H, maxLen, D] buffers and written through a narrow() view, which shares storage
    -- (measured: set_ and copy_ through a narrow view both reach the parent), so no
    -- concatenation op is needed. No cache means the plain full recompute, bit-identical
    -- to before: start is 0 and the mask is T x T.
    local start = 0
    local keys = k32
    local values = v32
    if cache ~= nil then
        start = cache.len
        local total = start + T
        assert(total <= cache.maxLen, "MultiheadAttention cache overflow")
        cache.k:narrow(2, start + 1, T):copy_(k32)
        cache.v:narrow(2, start + 1, T):copy_(v32)
        cache.len = total
        keys = cache.k:narrow(2, 1, total)
        values = cache.v:narrow(2, 1, total)
    end
    -- Task 194: the attention contractions go through einsum (batch label b = B*H),
    -- replacing the hand-written transpose/bmm chains.
    local scores = Einsum.einsum('bid,bjd->bij', q32, keys):mul(1 / math.sqrt(D))
    if s.causal then
        -- Query i may only see keys up to start + i, so the cached prefix shifts the
        -- causal boundary instead of extending it.
        local BH = B * H
        local KT = start + T
        local mask = TensorMod.new({BH, T, KT}, {dtype = Types.Enums.DType.Bool})
        mask:zero_()
        for b = 1, BH do
            for i = 1, T do
                for j = start + i + 1, KT do
                    mask:set_({b, i, j}, 1)
                end
            end
        end
        scores = scores:masked_fill(mask, -1e30)
    end
    local ctx32 = Einsum.einsum('bij,bjd->bid', Activations.softmax(scores, 3), values)
    local merged = ctx32:reshape({B, H, T, D}):transpose(2, 3):reshape({B, T, E})
    return Linear3d.Apply(outProj, merged)
end

MultiheadAttention.__call = ModuleBase.__call

return MultiheadAttention
