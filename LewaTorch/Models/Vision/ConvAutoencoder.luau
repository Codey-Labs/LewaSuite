--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Vision.ConvAutoencoder
--
-- Convolutional autoencoder: stride-2 conv encoder down to H/4 with
-- 16 channels, mirrored transpose-conv decoder back to the input
-- shape. forward returns {recon, loss} where loss is always the MSE
-- against the input (self-supervised: no targets needed).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
type StorageSpan = { buffer: buffer, offset: number, length: number }
type RawStorage = { GetSpans: (self: RawStorage, offset: number, length: number) -> { StorageSpan } }
type TensorWithStorage = Tensor & { _storageHandle: { storage: RawStorage } }
local ModuleBase = require(script.Parent.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Conv2d = require(script.Parent.Parent.Parent.Modules.Conv2d)
local ReLU = require(script.Parent.Parent.Parent.Modules.ReLU)
local Functional = require(script.Parent.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Parent.Core.Tensor.Tensor)

local ConvAutoencoder = {}
ConvAutoencoder.__index = ConvAutoencoder
setmetatable(ConvAutoencoder, {__index = ModuleBase})

export type ConvAutoencoderOutput = {
    recon: Tensor,
    loss: Tensor,
}

export type ConvAutoencoder = typeof(setmetatable({} :: {
    in_chans: number,
    img_size: number,
    width1: number,
    width2: number,
    enc1: Module,
    relu1: Module,
    enc2: Module,
    relu2: Module,
    relu3: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, ConvAutoencoder)) & Module

local function xavierTensor(shape: {number}): Tensor
    local fanIn = shape[2] * shape[3] * shape[4]
    local fanOut = shape[1] * shape[3] * shape[4]
    local std = math.sqrt(2 / (fanIn + fanOut))
    local xscale = std * math.sqrt(3)
    local w = TensorMod.new(shape)
    if not ModuleBase._skipInit then
        local total = shape[1] * shape[2] * shape[3] * shape[4]
        local storage = (w :: TensorWithStorage)._storageHandle.storage
        local spans = storage:GetSpans(0, total * 4)
        local si = 1
        local sp = spans[1]
        local buf, off, rem = sp.buffer, sp.offset, sp.length
        local done, nextYield = 0, 1048576
        while done < total do
            if rem < 4 then
                si += 1
                local nxt = spans[si]
                buf, off, rem = nxt.buffer, nxt.offset, nxt.length
            end
            local m = rem // 4
            for _ = 1, m do
                buffer.writef32(buf, off, (math.random() * 2 - 1) * xscale)
                off += 4
            end
            done += m
            rem -= m * 4
            if done >= nextYield then
                nextYield += 1048576
                if coroutine.isyieldable() then task.wait() end
            end
        end
    end
    w.requires_grad = true
    return w
end

function ConvAutoencoder.new(in_chans: number, img_size: number, width1: number?, width2: number?): ConvAutoencoder
    assert(in_chans >= 1 and in_chans % 1 == 0, "ConvAutoencoder in_chans must be a positive integer")
    assert(img_size >= 4 and img_size % 4 == 0, "ConvAutoencoder img_size must be a multiple of 4")
    -- Task new: width1/width2 scale the 8/16 default channels so the autoencoder
    -- can be built at larger sizes (Zoo presets 500K..10M). Defaults keep the old shape.
    local c1 = width1 or 8
    local c2 = width2 or 16
    assert(c1 >= 1 and c1 % 1 == 0, "ConvAutoencoder width1 must be a positive integer")
    assert(c2 >= 1 and c2 % 1 == 0, "ConvAutoencoder width2 must be a positive integer")
    local self: ConvAutoencoder = setmetatable(ModuleBase.new("ConvAutoencoder"), ConvAutoencoder) :: ConvAutoencoder
    ;self.in_chans = in_chans
    ;self.img_size = img_size
    ;self.width1 = c1
    ;self.width2 = c2
    self:register_module("enc1", Conv2d.new(in_chans, c1, 4, 2, 1, true))
    self:register_module("relu1", ReLU.new())
    self:register_module("enc2", Conv2d.new(c1, c2, 4, 2, 1, true))
    self:register_module("relu2", ReLU.new())
    self:register_module("relu3", ReLU.new())
    self:register_parameter("dec1_weight", xavierTensor({c2, c1, 4, 4}))
    local dec1b = TensorMod.new({c1})
    dec1b:zero_()
    dec1b.requires_grad = true
    self:register_parameter("dec1_bias", dec1b)
    self:register_parameter("dec2_weight", xavierTensor({c1, in_chans, 4, 4}))
    local dec2b = TensorMod.new({in_chans})
    dec2b:zero_()
    dec2b.requires_grad = true
    self:register_parameter("dec2_bias", dec2b)
    return self
end

function ConvAutoencoder:forward(input: Tensor): ConvAutoencoderOutput
    assert(input.ndim == 4, "ConvAutoencoder needs 4D [B,C,H,W] input")
    assert(input.shape[2] == self.in_chans, "ConvAutoencoder channel mismatch")
    assert(input.shape[3] == self.img_size and input.shape[4] == self.img_size, "ConvAutoencoder image size mismatch")
    local enc1: Module = self.enc1
    local relu1: Module = self.relu1
    local enc2: Module = self.enc2
    local relu2: Module = self.relu2
    local relu3: Module = self.relu3
    local z = relu2:forward(enc2:forward(relu1:forward(enc1:forward(input))))
    local d1w: Tensor = self._parameters["dec1_weight"]
    local d1b: Tensor = self._parameters["dec1_bias"]
    local d2w: Tensor = self._parameters["dec2_weight"]
    local d2b: Tensor = self._parameters["dec2_bias"]
    local y = relu3:forward(Functional.conv_transpose2d(z, d1w, d1b, 2, 1))
    local recon = Functional.conv_transpose2d(y, d2w, d2b, 2, 1)
    return {recon = recon, loss = Functional.mse_loss(recon, input)}
end

ConvAutoencoder.__call = ModuleBase.__call

return ConvAutoencoder
