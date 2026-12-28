--!strict
--!optimize 2
local Int128={}
export type Wide128={w0:number,w1:number,w2:number,w3:number}
function Int128.Encode(v: number | Wide128): Wide128
    if type(v)=="table" then
        return {w0=bit32.band(v.w0 or 0,0xFFFFFFFF),w1=bit32.band(v.w1 or 0,0xFFFFFFFF),w2=bit32.band(v.w2 or 0,0xFFFFFFFF),w3=bit32.band(v.w3 or 0,0xFFFFFFFF)}
    elseif type(v)=="number" then
        local n=v
        local w0=bit32.band(n,0xFFFFFFFF)
        local w1=bit32.band(math.floor(n/4294967296),0xFFFFFFFF)
        return {w0=w0,w1=w1,w2=0,w3=0}
    else return {w0=0,w1=0,w2=0,w3=0} end
end
function Int128.Read(buf:buffer,offset:number):Wide128
    return {w0=buffer.readu32(buf,offset),w1=buffer.readu32(buf,offset+4),w2=buffer.readu32(buf,offset+8),w3=buffer.readu32(buf,offset+12)}
end
function Int128.Write(buf: buffer, offset: number, v: number | Wide128)
    local w=Int128.Encode(v)
    buffer.writeu32(buf,offset,w.w0)
    buffer.writeu32(buf,offset+4,w.w1)
    buffer.writeu32(buf,offset+8,w.w2)
    buffer.writeu32(buf,offset+12,w.w3)
end
return Int128
