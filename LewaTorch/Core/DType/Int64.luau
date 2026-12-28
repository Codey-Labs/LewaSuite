--!strict
--!optimize 2
local Int64 = {}
export type Wide = { lo: number, hi: number }
function Int64.EncodeU64(v: number | Wide): Wide
    if type(v)=="table" then
        return { lo = bit32.band(v.lo, 0xFFFFFFFF), hi = bit32.band(v.hi, 0xFFFFFFFF) }
    elseif type(v)=="number" then
        local n=v
        local lo=bit32.band(n, 0xFFFFFFFF)
        local hi=bit32.band(math.floor(n/4294967296), 0xFFFFFFFF)
        return {lo=lo,hi=hi}
    else return {lo=0,hi=0} end
end
function Int64.DecodeU64(w: Wide): Wide return {lo=bit32.band(w.lo,0xFFFFFFFF),hi=bit32.band(w.hi,0xFFFFFFFF)} end
function Int64.ReadU64(buf: buffer, offset: number): Wide
    return {lo=buffer.readu32(buf,offset),hi=buffer.readu32(buf,offset+4)}
end
function Int64.WriteU64(buf: buffer, offset: number, v: number | Wide)
    local w=Int64.EncodeU64(v)
    buffer.writeu32(buf,offset,w.lo)
    buffer.writeu32(buf,offset+4,w.hi)
end
Int64.ReadI64=Int64.ReadU64
Int64.WriteI64=Int64.WriteU64
Int64.Read=Int64.ReadU64
Int64.Write=Int64.WriteU64
return Int64
