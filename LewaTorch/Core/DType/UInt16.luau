--!strict
local UInt16 = {}
function UInt16.Read(buf: buffer, offset: number): number
    return buffer.readu16(buf, offset)
end
function UInt16.Write(buf: buffer, offset: number, v: number)
    buffer.writeu16(buf, offset, v)
end
return UInt16
