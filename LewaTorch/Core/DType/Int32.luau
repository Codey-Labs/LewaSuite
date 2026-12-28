--!strict
local Int32 = {}
function Int32.Read(buf: buffer, offset: number): number
    return buffer.readi32(buf, offset)
end
function Int32.Write(buf: buffer, offset: number, v: number)
    buffer.writei32(buf, offset, v)
end
return Int32
