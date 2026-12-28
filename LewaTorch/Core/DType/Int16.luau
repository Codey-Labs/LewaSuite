--!strict
local Int16 = {}
function Int16.Read(buf: buffer, offset: number): number
    return buffer.readi16(buf, offset)
end
function Int16.Write(buf: buffer, offset: number, v: number)
    buffer.writei16(buf, offset, v)
end
return Int16
