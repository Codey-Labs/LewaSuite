--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.BFloat16  bfloat16 codec (top 16 bits of IEEE 754 binary32)
--////////////////////////////////////////////////////////////////////

local BFloat16 = {}

local scratch = buffer.create(4)

-- Encode number to bf16 bits (0..65535), round-to-nearest-even.
-- NaN maps to quiet NaN; overflow maps to inf (matches torch).
function BFloat16.Encode(value: number): number
    if value ~= value then -- NaN
        return 0x7FC0 -- qNaN
    end
    buffer.writef32(scratch, 0, value)
    local bits = buffer.readu32(scratch, 0)
    local lsb = bit32.band(bit32.rshift(bits, 16), 1)
    return bit32.rshift(bits + (0x7FFF + lsb), 16)
end

-- Decode bf16 bits to number (exact: bf16 values are a subset of f32).
function BFloat16.Decode(bits: number): number
    buffer.writeu8(scratch, 0, 0)
    buffer.writeu8(scratch, 1, 0)
    buffer.writeu16(scratch, 2, bits)
    return buffer.readf32(scratch, 0)
end

function BFloat16.Read(buf: buffer, offset: number): number
    return BFloat16.Decode(buffer.readu16(buf, offset))
end

function BFloat16.Write(buf: buffer, offset: number, value: number)
    buffer.writeu16(buf, offset, BFloat16.Encode(value))
end

return BFloat16
