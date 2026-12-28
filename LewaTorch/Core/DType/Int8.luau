--!strict
local Int8 = {}
function Int8.Read(buf: buffer, offset: number): number
    return buffer.readi8(buf, offset)
end
function Int8.Write(buf: buffer, offset: number, v: number)
    buffer.writei8(buf, offset, v)
end
return Int8
