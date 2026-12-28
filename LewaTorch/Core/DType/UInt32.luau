--!strict
local UInt32 = {}
function UInt32.Read(buf: buffer, offset: number): number
    return buffer.readu32(buf, offset)
end
function UInt32.Write(buf: buffer, offset: number, v: number)
    buffer.writeu32(buf, offset, v)
end
return UInt32
