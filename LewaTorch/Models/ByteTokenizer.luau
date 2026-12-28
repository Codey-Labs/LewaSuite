--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.ByteTokenizer
--
-- Byte-level tokenizer for the language presets. Every UTF-8 byte is
-- one token, ids 1..256 (1-based like every LewaTorch embedding). The
-- BERT presets reserve id 257 as [MASK] (ByteTokenizer.MaskId).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local ByteTokenizer = {}
ByteTokenizer.VocabSize = 256
ByteTokenizer.MaskId = 257

-- Text -> [1, T] Int64 tensor of 1-based ids (byte + 1).
function ByteTokenizer.Encode(text: string): Tensor
    assert(type(text) == "string", "ByteTokenizer.Encode expects a string")
    local n = #text
    assert(n >= 1, "ByteTokenizer.Encode needs at least one byte")
    local t = TensorMod.new({ 1, n }, { dtype = Types.Enums.DType.Int64 })
    for i = 1, n do
        t:set_({ 1, i }, string.byte(text, i) + 1)
    end
    return t
end

-- [1, T] or [T] token tensor -> string. [MASK] (257) has no byte and is skipped.
function ByteTokenizer.Decode(tokens: Tensor): string
    local shape = tokens.shape
    local flat = tokens
    if #shape == 2 then
        assert(shape[1] == 1, "ByteTokenizer.Decode expects [1, T] or [T] tokens")
        flat = tokens:reshape({ shape[2] })
    elseif #shape ~= 1 then
        error("ByteTokenizer.Decode expects [1, T] or [T] tokens")
    end
    local n = flat.shape[1]
    local chars: { string } = table.create(n)
    local count = 0
    for i = 1, n do
        local id = math.floor(flat:get({ i }) + 0.5)
        if id >= 1 and id <= 256 then
            count += 1
            chars[count] = string.char(id - 1)
        end
    end
    return table.concat(chars, "", 1, count)
end

return ByteTokenizer
