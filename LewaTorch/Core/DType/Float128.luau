--!strict
--!optimize 2
local Float128={}
export type Wide128={w0:number,w1:number,w2:number,w3:number}
function Float128.Encode(v: Wide128): Wide128
    if type(v)=="table" then return {w0=v.w0 or 0,w1=v.w1 or 0,w2=v.w2 or 0,w3=v.w3 or 0}
    else return {w0=0,w1=0,w2=0,w3=0} end
end
function Float128.Read(buf:buffer,offset:number):Wide128
    return {w0=buffer.readu32(buf,offset),w1=buffer.readu32(buf,offset+4),w2=buffer.readu32(buf,offset+8),w3=buffer.readu32(buf,offset+12)}
end
function Float128.Write(buf: buffer, offset: number, v: Wide128)
    local w=Float128.Encode(v)
    buffer.writeu32(buf,offset,w.w0)
    buffer.writeu32(buf,offset+4,w.w1)
    buffer.writeu32(buf,offset+8,w.w2)
    buffer.writeu32(buf,offset+12,w.w3)
end
return Float128
