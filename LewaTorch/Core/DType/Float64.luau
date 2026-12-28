--!strict
local Float64 = {}
function Float64.Read(buf: buffer, offset: number): number
    return buffer.readf64(buf, offset)
end
function Float64.Write(buf: buffer, offset: number, v: number)
    buffer.writef64(buf, offset, v)
end
return Float64
