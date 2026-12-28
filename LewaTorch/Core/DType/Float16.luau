--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Float16  IEEE 754 binary16 codec
--////////////////////////////////////////////////////////////////////

local Float16 = {}

-- Encode F32 number to binary16 bits (0..65535)
function Float16.Encode(value: number): number
    if value ~= value then -- NaN
        return 0x7E00 -- qNaN
    end
    local sign = 0
    if value < 0 or (value == 0 and 1/value == -math.huge) then
        sign = 0x8000
        value = -value
    end
    if value == math.huge then
        return bit32.bor(sign, 0x7C00)
    end
    if value == 0 then
        return sign
    end
    -- Use frexp-like decomposition
    -- Clamp to binary16 range
    -- binary16: 1 sign, 5 exp (bias 15), 10 frac
    local exp = math.floor(math.log(value) / math.log(2))
    -- Normalize
    local mant = value / (2 ^ exp)
    -- mant in [1,2)
    if exp < -24 then
        -- underflow to zero
        return sign
    elseif exp < -14 then
        -- subnormal
        -- value = mant * 2^exp, need to shift to 2^-14 * (frac/1024)
        -- subnormal mantissa = round(value * 2^24)  (since 2^14 * 2^10 = 2^24)
        local scaled = math.floor(value * 16777216 + 0.5) -- 2^24
        if scaled == 0 then return sign end
        if scaled >= 1024 then scaled = 1023 end -- shouldn't happen
        return bit32.bor(sign, scaled)
    elseif exp > 15 then
        -- overflow to inf
        return bit32.bor(sign, 0x7C00)
    else
        local e = exp + 15
        local frac = math.floor((mant - 1) * 1024 + 0.5)
        if frac >= 1024 then
            frac = 0
            e += 1
            if e >= 31 then
                return bit32.bor(sign, 0x7C00)
            end
        end
        return bit32.bor(sign, bit32.bor(bit32.lshift(e, 10), frac))
    end
end

function Float16.Decode(bits: number): number
    bits = bit32.band(bits, 0xFFFF)
    local sign = if bit32.band(bits, 0x8000) ~= 0 then -1 else 1
    local exp = bit32.band(bit32.rshift(bits, 10), 0x1F)
    local frac = bit32.band(bits, 0x3FF)
    if exp == 0 then
        if frac == 0 then
            return sign * 0.0
        else
            -- subnormal: value = frac/1024 * 2^-14
            return sign * (frac / 1024) * (2 ^ -14)
        end
    elseif exp == 31 then
        if frac == 0 then
            return sign * math.huge
        else
            return 0/0 -- NaN
        end
    else
        return sign * (1 + frac/1024) * (2 ^ (exp - 15))
    end
end

function Float16.Read(buf: buffer, offset: number): number
    local bits = buffer.readu16(buf, offset)
    return Float16.Decode(bits)
end

function Float16.Write(buf: buffer, offset: number, value: number)
    buffer.writeu16(buf, offset, Float16.Encode(value))
end

return Float16
