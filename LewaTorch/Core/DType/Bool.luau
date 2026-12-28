--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- DType.Bool
--////////////////////////////////////////////////////////////////////
local Bool = {}
function Bool.Encode(v: number | boolean): number
    if v == true or v == 1 then return 1 end
    if v == false or v == 0 then return 0 end
    return if (v ~= 0 and v ~= false) then 1 else 0
end
function Bool.Decode(b: number): number
    return if b ~= 0 then 1 else 0
end
function Bool.Read(buf: buffer, offset: number): number
    return Bool.Decode(buffer.readu8(buf, offset))
end
function Bool.Write(buf: buffer, offset: number, value: number | boolean)
    buffer.writeu8(buf, offset, Bool.Encode(value))
end
return Bool
