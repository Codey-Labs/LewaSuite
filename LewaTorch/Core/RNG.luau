--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.RNG  deterministic xorshift32 stream for stochastic ops
--
-- Task 208: math.random has no state snapshot API, so checkpoint recompute
-- cannot restore the exact dropout mask. This module owns a small explicit
-- xorshift32 stream; Dropout uses it by default and Checkpoint captures/restores
-- its state around recomputation.
--////////////////////////////////////////////////////////////////////
local RNG = {}
local state: number = 1
local initialSeed: number = 0

function RNG.seed(n: number)
	assert(type(n) == "number" and n == math.floor(n) and n >= 0 and n <= 2147483647,
		"RNG.seed: expected an integer in 0..2147483647")
	local s = n % 4294967296
	if s == 0 then s = 1 end
	state = s
	initialSeed = n
end

function RNG.get_state(): number
	return state
end

function RNG.set_state(s: number)
	assert(type(s) == "number" and s == math.floor(s) and s >= 0 and s <= 4294967295,
		"RNG.set_state: expected an integer in 0..4294967295")
	local v = s % 4294967296
	if v == 0 then v = 1 end
	state = v
end

function RNG.initial_seed(): number
	return initialSeed
end

function RNG.next_u32(): number
	local x = state
	if x == 0 then x = 1 end
	x = bit32.bxor(x, bit32.lshift(x, 13))
	x = bit32.bxor(x, bit32.rshift(x, 17))
	x = bit32.bxor(x, bit32.lshift(x, 5))
	state = x
	return x
end

function RNG.uniform(): number
	return RNG.next_u32() / 4294967296
end

return RNG
