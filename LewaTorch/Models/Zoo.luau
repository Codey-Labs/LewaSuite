--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Zoo
--
-- Size presets for every model family, from ~500K to ~10M parameters.
-- A preset is a plain config table in the exact shape that
-- Models.Pretrained uses (kind + config) and that Pretrained.Load
-- builds. Pack names follow the family and size: `nanogpt-toy-500K`.
--
-- Language presets read UTF-8 bytes as token ids 1..256 (see
-- Models.ByteTokenizer). Vision presets use 32x32 single-channel
-- images and 10 classes.
--////////////////////////////////////////////////////////////////////

local Zoo = {}

export type Preset = { [string]: number }

local SIZES = { "500K", "1M", "3M", "5M", "10M" }

Zoo.Sizes = SIZES

-- nanoGPT and BERT: feature dim, layers, heads, block size, byte vocab.
-- n_embd is divisible by n_head; heads are 32-64 wide.
local GPT = {
    ["500K"] = { vocab_size = 256, block_size = 256, n_layer = 2, n_head = 4, n_embd = 128, dropout = 0, bias = 0 },
    ["1M"] = { vocab_size = 256, block_size = 256, n_layer = 2, n_head = 6, n_embd = 192, dropout = 0, bias = 0 },
    ["3M"] = { vocab_size = 256, block_size = 256, n_layer = 3, n_head = 8, n_embd = 280, dropout = 0, bias = 0 },
    ["5M"] = { vocab_size = 256, block_size = 256, n_layer = 3, n_head = 8, n_embd = 368, dropout = 0, bias = 0 },
    ["10M"] = { vocab_size = 256, block_size = 256, n_layer = 3, n_head = 8, n_embd = 512, dropout = 0, bias = 0 },
}

-- BERT reserves token 257 as [MASK], so its vocab is 257.
local BERT = {
    ["500K"] = { vocab_size = 257, block_size = 256, n_layer = 2, n_head = 4, n_embd = 128, dropout = 0, bias = 0 },
    ["1M"] = { vocab_size = 257, block_size = 256, n_layer = 2, n_head = 6, n_embd = 192, dropout = 0, bias = 0 },
    ["3M"] = { vocab_size = 257, block_size = 256, n_layer = 3, n_head = 8, n_embd = 280, dropout = 0, bias = 0 },
    ["5M"] = { vocab_size = 257, block_size = 256, n_layer = 3, n_head = 8, n_embd = 368, dropout = 0, bias = 0 },
    ["10M"] = { vocab_size = 257, block_size = 256, n_layer = 3, n_head = 8, n_embd = 512, dropout = 0, bias = 0 },
}

-- LSTM language model: embd = hidden so the head ties to the embedding.
local LSTM = {
    ["500K"] = { vocab_size = 256, n_embd = 232, n_hidden = 232, n_layer = 1, dropout = 0 },
    ["1M"] = { vocab_size = 256, n_embd = 336, n_hidden = 336, n_layer = 1, dropout = 0 },
    ["3M"] = { vocab_size = 256, n_embd = 592, n_hidden = 592, n_layer = 1, dropout = 0 },
    ["5M"] = { vocab_size = 256, n_embd = 768, n_hidden = 768, n_layer = 1, dropout = 0 },
    ["10M"] = { vocab_size = 256, n_embd = 1088, n_hidden = 1088, n_layer = 1, dropout = 0 },
}

-- ViT: 32x32 image, 4x4 patches (64 patches + CLS), 10 classes.
local VIT = {
    ["500K"] = { img_size = 32, patch_size = 4, in_chans = 1, num_classes = 10, embed_dim = 112, depth = 3, nhead = 4, mlp_dim = 448, dropout = 0 },
    ["1M"] = { img_size = 32, patch_size = 4, in_chans = 1, num_classes = 10, embed_dim = 160, depth = 3, nhead = 8, mlp_dim = 640, dropout = 0 },
    ["3M"] = { img_size = 32, patch_size = 4, in_chans = 1, num_classes = 10, embed_dim = 240, depth = 4, nhead = 8, mlp_dim = 960, dropout = 0 },
    ["5M"] = { img_size = 32, patch_size = 4, in_chans = 1, num_classes = 10, embed_dim = 320, depth = 4, nhead = 8, mlp_dim = 1280, dropout = 0 },
    ["10M"] = { img_size = 32, patch_size = 4, in_chans = 1, num_classes = 10, embed_dim = 448, depth = 4, nhead = 8, mlp_dim = 1792, dropout = 0 },
}

-- SimpleCNN: two 3x3 convs (8, 16 channels), two pools, two linear layers.
local CNN = {
    ["500K"] = { in_chans = 1, img_size = 32, num_classes = 10, hidden = 485 },
    ["1M"] = { in_chans = 1, img_size = 32, num_classes = 10, hidden = 970 },
    ["3M"] = { in_chans = 1, img_size = 32, num_classes = 10, hidden = 2930 },
    ["5M"] = { in_chans = 1, img_size = 32, num_classes = 10, hidden = 4880 },
    ["10M"] = { in_chans = 1, img_size = 32, num_classes = 10, hidden = 9760 },
}

-- ConvAutoencoder: width1/width2 scale the 8/16 default channels.
local CONVAE = {
    ["500K"] = { in_chans = 1, img_size = 32, width1 = 124, width2 = 124 },
    ["1M"] = { in_chans = 1, img_size = 32, width1 = 176, width2 = 176 },
    ["3M"] = { in_chans = 1, img_size = 32, width1 = 304, width2 = 304 },
    ["5M"] = { in_chans = 1, img_size = 32, width1 = 392, width2 = 392 },
    ["10M"] = { in_chans = 1, img_size = 32, width1 = 556, width2 = 560 },
}

local PRESETS: { [string]: { [string]: Preset } } = {
    nanogpt = GPT,
    bert = BERT,
    lstmlm = LSTM,
    vit = VIT,
    simplecnn = CNN,
    convae = CONVAE,
}

-- The six families call "cnn" simplecnn in the constructor registry.
local KIND_ALIAS = { cnn = "simplecnn" }

local function familyOf(kind: string): string
    return KIND_ALIAS[kind] or kind
end

function Zoo.Kinds(): { string }
    return { "nanogpt", "bert", "lstmlm", "vit", "simplecnn", "convae" }
end

function Zoo.Get(kind: string, size: string): Preset
    local fam = familyOf(kind)
    local tableFor = PRESETS[fam]
    assert(tableFor ~= nil, "Zoo.Get: unknown model family '" .. tostring(kind) .. "'")
    local cfg = tableFor[size]
    assert(cfg ~= nil, "Zoo.Get: unknown size '" .. tostring(size) .. "' for " .. fam)
    local copy: Preset = {}
    for k, v in pairs(cfg) do copy[k] = v end
    return copy
end

function Zoo.PackName(kind: string, size: string): string
    local fam = familyOf(kind)
    assert(PRESETS[fam] ~= nil, "Zoo.PackName: unknown model family '" .. tostring(kind) .. "'")
    assert(PRESETS[fam][size] ~= nil, "Zoo.PackName: unknown size '" .. tostring(size) .. "' for " .. fam)
    return fam .. "-toy-" .. size
end

function Zoo.AllNames(): { string }
    local out: { string } = {}
    for _, fam in ipairs(Zoo.Kinds()) do
        for _, size in ipairs(SIZES) do
            table.insert(out, fam .. "-toy-" .. size)
        end
    end
    return out
end

-- Exact parameter count for a config, matching the constructors below.
-- Kept in lockstep with the modules and pinned by VerificationExtra4.
function Zoo.ParamCount(kind: string, cfg: Preset): number
    local fam = familyOf(kind)
    if fam == "nanogpt" or fam == "bert" then
        local V = cfg.vocab_size
        local T = cfg.block_size
        local L = cfg.n_layer
        local C = cfg.n_embd
        -- wte (tied to the head) + wpe + L pre-norm blocks + final layer norm.
        -- Block: 4*(C^2+C) attention + (4C^2+4C) + (4C^2+C) FFN + 4C layer norm.
        return V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C
    elseif fam == "lstmlm" then
        local V = cfg.vocab_size
        local E = cfg.n_embd
        local H = cfg.n_hidden
        local L = cfg.n_layer or 1
        -- Head is tied when embd == hidden; otherwise a separate H*V head.
        local head = if E == H then 0 else H * V
        local first = (E * 4 * H + 4 * H) + (4 * H * H)
        local rest = (L - 1) * (8 * H * H + 4 * H)
        return V * E + first + rest + head
    elseif fam == "vit" then
        local P = cfg.patch_size
        local E = cfg.embed_dim
        local N = (cfg.img_size // P) ^ 2
        local D = cfg.depth
        local nc = cfg.num_classes
        local ic = cfg.in_chans
        return E * ic * P * P + E + E + (N + 1) * E + D * (12 * E * E + 13 * E) + 2 * E + E * nc + nc
    elseif fam == "simplecnn" then
        local ic = cfg.in_chans
        local nc = cfg.num_classes
        local h = cfg.hidden or 64
        local side = cfg.img_size // 4
        local flat = 16 * side * side
        return (8 * ic * 9 + 8) + (16 * 8 * 9 + 16) + (flat * h + h) + (h * nc + nc)
    elseif fam == "convae" then
        local c1 = cfg.width1 or 8
        local c2 = cfg.width2 or 16
        local ic = cfg.in_chans
        return (c1 * ic * 16 + c1) + (c2 * c1 * 16 + c2) + (c2 * c1 * 16 + c1) + (c1 * ic * 16 + ic)
    end
    error("Zoo.ParamCount: unknown model family '" .. tostring(kind) .. "'")
end

return Zoo
