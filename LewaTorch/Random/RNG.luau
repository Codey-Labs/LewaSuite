--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Random.RNG  deterministic RNG (xorshift)
--////////////////////////////////////////////////////////////////////
local RNG = {}
RNG.__index = RNG
export type RNG = typeof(setmetatable({} :: { state: number }, RNG))
function RNG.new(seed: number?): RNG
    local self = setmetatable({state = seed or 12345}, RNG) :: RNG
    return self
end
function RNG:uniform(): number
    -- xorshift32
    local x = self.state
    x = bit32.bxor(x, bit32.lshift(x, 13))
    x = bit32.bxor(x, bit32.rshift(x, 17))
    x = bit32.bxor(x, bit32.lshift(x, 5))
    self.state = bit32.band(x, 0xFFFFFFFF)
    return (self.state % 1000000) / 1000000
end
function RNG:normal(): number
    local u1 = math.max(self:uniform(), 1e-7)
    local u2 = self:uniform()
    return math.sqrt(-2*math.log(u1)) * math.cos(2*math.pi*u2)
end
function RNG:randint(low: number, high: number): number
    return math.floor(self:uniform() * (high - low)) + low
end
function RNG:randperm(n: number): {number}
    assert(n >= 1, "randperm needs n >= 1")
    local out: {number} = {}
    for i = 1, n do out[i] = i end
    for i = n, 2, -1 do
        local j = self:randint(1, i + 1)
        out[i], out[j] = out[j], out[i]
    end
    return out
end
return RNG