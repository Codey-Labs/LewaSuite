--!strict
local UInt8 = {}
function UInt8.Read(buf: buffer, offset: number): number
    return buffer.readu8(buf, offset)
end
function UInt8.Write(buf: buffer, offset: number, v: number)
    buffer.writeu8(buf, offset, v)
end
return UInt8
