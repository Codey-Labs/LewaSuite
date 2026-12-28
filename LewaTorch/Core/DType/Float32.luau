--!strict
local Float32 = {}
function Float32.Read(buf: buffer, offset: number): number
    return buffer.readf32(buf, offset)
end
function Float32.Write(buf: buffer, offset: number, v: number)
    buffer.writef32(buf, offset, v)
end
return Float32
