--!strict
--!optimize 2
-- Every time call in LewaHTTP goes through this module.

local function Now(): number
	return os.clock()
end

local function Epoch(): number
	return os.time()
end

local function Sleep(seconds: number): ()
	task.wait(seconds)
end

local function Random(): number
	return math.random()
end

return table.freeze({
	Now = Now,
	Epoch = Epoch,
	Sleep = Sleep,
	Random = Random,
})
