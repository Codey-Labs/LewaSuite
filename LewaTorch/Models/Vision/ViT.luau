--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.ViT
--
-- Vision Transformer: non-overlapping patch embedding via Conv2d,
-- learnable CLS token + position embedding, TransformerEncoder
-- layers, final LayerNorm, linear head over the CLS readout.
-- Assembly is differentiable throughout (expand + cat).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Conv2d = require(script.Parent.Parent.Parent.Modules.Conv2d)
local Dropout = require(script.Parent.Parent.Parent.Modules.Dropout)
local LayerNorm = require(script.Parent.Parent.Parent.Modules.LayerNorm)
local Linear = require(script.Parent.Parent.Parent.Modules.Linear)
local TransformerEncoderLayer = require(script.Parent.Parent.Parent.Modules.TransformerEncoderLayer)
local TensorMod = require(script.Parent.Parent.Parent.Core.Tensor.Tensor)

local ViT = {}
ViT.__index = ViT
setmetatable(ViT, {__index = ModuleBase})

export type ViT = typeof(setmetatable({} :: {
    img_size: number,
    patch_size: number,
    in_chans: number,
    num_classes: number,
    embed_dim: number,
    num_patches: number,
    _blocks: { Module },
    patch_embed: Module,
    drop: Module,
    norm: Module,
    head: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  ViT)) & Module

function ViT.new(img_size: number, patch_size: number, in_chans: number, num_classes: number, embed_dim: number, depth: number, nhead: number, mlp_dim: number?, dropout: number?): ViT
    assert(type(img_size) == "number" and img_size >= 1 and img_size % 1 == 0, "ViT img_size must be a positive integer, got " .. tostring(img_size))
    assert(type(patch_size) == "number" and patch_size >= 1 and patch_size % 1 == 0, "ViT patch_size must be a positive integer, got " .. tostring(patch_size))
    assert(img_size % patch_size == 0, "ViT img_size must be divisible by patch_size")
    assert(type(in_chans) == "number" and in_chans >= 1 and in_chans % 1 == 0, "ViT in_chans must be a positive integer, got " .. tostring(in_chans))
    assert(type(num_classes) == "number" and num_classes >= 1 and num_classes % 1 == 0, "ViT num_classes must be a positive integer, got " .. tostring(num_classes))
    assert(type(embed_dim) == "number" and embed_dim >= 1 and embed_dim % 1 == 0, "ViT embed_dim must be a positive integer, got " .. tostring(embed_dim))
    assert(type(nhead) == "number" and nhead >= 1 and nhead % 1 == 0, "ViT nhead must be a positive integer, got " .. tostring(nhead))
    assert(embed_dim % nhead == 0, "ViT embed_dim must split evenly across nhead")
    assert(type(depth) == "number" and depth >= 1 and depth % 1 == 0, "ViT depth must be a positive integer, got " .. tostring(depth))
    local ff = mlp_dim or 4 * embed_dim
    assert(type(ff) == "number" and ff >= 1 and ff % 1 == 0, "ViT mlp_dim must be a positive integer, got " .. tostring(ff))
    local p = dropout or 0.0
    assert(type(p) == "number" and p == p and p >= 0 and p < 1, "ViT dropout must be in [0, 1), got " .. tostring(p))
    local self: ViT = setmetatable(ModuleBase.new("ViT"), ViT) :: ViT
    local patchesPerSide = img_size // patch_size
    local numPatches = patchesPerSide * patchesPerSide
    ;self.img_size = img_size
    ;self.patch_size = patch_size
    ;self.in_chans = in_chans
    ;self.num_classes = num_classes
    ;self.embed_dim = embed_dim
    ;self.num_patches = numPatches
    self:register_module("patch_embed", Conv2d.new(in_chans, embed_dim, patch_size, patch_size, 0, true))
    local cls = TensorMod.new({1, 1, embed_dim})
    if not ModuleBase._skipInit then
        for e = 1, embed_dim do cls:set_({1, 1, e}, (math.random() * 2 - 1) * 0.02) end
    end
    cls.requires_grad = true
    self:register_parameter("cls_token", cls)
    local pos = TensorMod.new({1, numPatches + 1, embed_dim})
    pos:zero_()
    pos.requires_grad = true
    self:register_parameter("pos_embed", pos)
    self:register_module("drop", Dropout.new(p))
    ;self._blocks = {}
    for i = 1, depth do
        local b = TransformerEncoderLayer.new(embed_dim, nhead, ff, p, "gelu")
        self:register_module("block" .. i, b)
        table.insert(self._blocks, b)
    end
    self:register_module("norm", LayerNorm.new({embed_dim}))
    self:register_module("head", Linear.new(embed_dim, num_classes, true))
    return self
end

function ViT:forward(input: Tensor): Tensor
    if type(input) ~= "table" or input.shape == nil then
        error("ViT: input must be a Tensor, got " .. type(input), 2)
    end
    assert(input.ndim == 4, "ViT needs 4D [B,C,H,W] input, got ndim " .. tostring(input.ndim))
    local B = input.shape[1]
    assert(input.shape[2] == self.in_chans, "ViT channel mismatch")
    assert(input.shape[3] == self.img_size and input.shape[4] == self.img_size, "ViT image size mismatch")
    local E = self.embed_dim
    local N = self.num_patches
    local patchEmbed: Module = self.patch_embed
    local drop: Module = self.drop
    local norm: Module = self.norm
    local head: Module = self.head
    local clsToken: Tensor = self._parameters["cls_token"]
    local posEmbed: Tensor = self._parameters["pos_embed"]
    local xp = patchEmbed:forward(input)
    local h = xp.shape[3]
    local w = xp.shape[4]
    assert(h * w == N, "ViT patch grid mismatch")
    local seq = xp:flatten(2):reshape({B, E, N}):transpose(2, 3)
    local full = clsToken:expand({B, 1, E}):cat({seq}, 2)
    local y = drop:forward(full:add(posEmbed))
    for _, b in ipairs(self._blocks) do
        y = (b :: Module):forward(y)
    end
    y = norm:forward(y)
    local clsOut = y:narrow(2, 1, 1):squeeze(2)
    return head:forward(clsOut)
end

ViT.__call = ModuleBase.__call

return ViT
