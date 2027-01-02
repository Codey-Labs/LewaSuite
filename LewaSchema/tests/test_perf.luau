local Harness = require("./harness")
local L = Harness.LoadMain()

local N = 100000
local suite = Harness.suite("perf")

local Order = L.Object({
	Id = L.String():min(1):max(32),
	Customer = L.Object({
		Name = L.String():min(1):max(60),
		Email = L.String():email(),
	}),
	Items = L.Array(L.Object({
		Sku = L.String():pattern("^[A-Z0-9_-]+$"),
		Quantity = L.Integer():min(1):max(99),
		Price = L.Number():min(0),
		Tags = L.Array(L.String():max(24)):max(8):unique(),
	}))
		:min(1)
		:max(32),
	Total = L.Number():min(0),
	Discount = L.Number():min(0):max(100):default(0),
	Note = L.Nil(L.String():max(200)),
})

local payload = {
	Id = "order_123",
	Customer = { Name = "Ada Lovelace", Email = "ada@example.com" },
	Items = {
		{ Sku = "SWORD_01", Quantity = 2, Price = 25, Tags = { "weapon", "melee" } },
		{ Sku = "SHIELD_02", Quantity = 1, Price = 40, Tags = { "armor" } },
		{ Sku = "POTION_03", Quantity = 3, Price = 5, Tags = { "consumable" } },
	},
	Total = 105,
	Note = "Deliver to the castle.",
}

local function isDenseList(value): boolean
	local count = 0
	for key in pairs(value) do
		if type(key) ~= "number" or key < 1 or key % 1 ~= 0 then
			return false
		end
		count += 1
	end
	return count == #value
end

local function handWritten(v): boolean
	if type(v) ~= "table" then
		return false
	end
	if type(v.Id) ~= "string" or #v.Id < 1 or #v.Id > 32 then
		return false
	end
	local customer = v.Customer
	if type(customer) ~= "table" then
		return false
	end
	if type(customer.Name) ~= "string" or #customer.Name < 1 or #customer.Name > 60 then
		return false
	end
	local email = customer.Email
	if type(email) ~= "string" or not string.match(email, "^[%w%.%_%+%-]+@[%w%-]+%.[%a]+$") then
		return false
	end
	local items = v.Items
	if type(items) ~= "table" or not isDenseList(items) then
		return false
	end
	local itemCount = #items
	if itemCount < 1 or itemCount > 32 then
		return false
	end
	for i = 1, itemCount do
		local item = items[i]
		if type(item) ~= "table" then
			return false
		end
		if type(item.Sku) ~= "string" or not string.match(item.Sku, "^[A-Z0-9_%-]+$") then
			return false
		end
		if type(item.Quantity) ~= "number" or item.Quantity % 1 ~= 0 or item.Quantity < 1 or item.Quantity > 99 then
			return false
		end
		if type(item.Price) ~= "number" or item.Price < 0 or item.Price ~= item.Price then
			return false
		end
		local tags = item.Tags
		if type(tags) ~= "table" or not isDenseList(tags) then
			return false
		end
		local tagCount = #tags
		if tagCount > 8 then
			return false
		end
		local seen = {}
		for j = 1, tagCount do
			local tag = tags[j]
			if type(tag) ~= "string" or #tag > 24 then
				return false
			end
			if seen[tag] then
				return false
			end
			seen[tag] = true
		end
	end
	if type(v.Total) ~= "number" or v.Total < 0 or v.Total ~= v.Total then
		return false
	end
	if v.Discount ~= nil then
		if type(v.Discount) ~= "number" or v.Discount < 0 or v.Discount > 100 or v.Discount ~= v.Discount then
			return false
		end
	end
	if v.Note ~= nil then
		if type(v.Note) ~= "string" or #v.Note > 200 then
			return false
		end
	end
	return true
end

local function run(label: string, fn: () -> boolean): number
	for _ = 1, 1000 do
		fn()
	end
	local passed = 0
	local start = os.clock()
	for _ = 1, N do
		if fn() then
			passed += 1
		end
	end
	local elapsed = os.clock() - start
	assert(passed == N, label .. " must pass every check")
	return elapsed
end

suite:eq(Order:IsValid(payload), true, "schema accepts payload")
suite:eq(handWritten(payload), true, "hand-written accepts payload")

local schemaValidTime = run("IsValid", function()
	return Order:IsValid(payload)
end)
local handTime = run("handWritten", function()
	return handWritten(payload)
end)
local validateTime = run("Validate", function()
	local r = Order:Validate(payload)
	return r.OK
end)

local function report(label: string, seconds: number)
	local ms = seconds * 1000
	local nsPer = seconds / N * 1e9
	print(string.format("  %-12s %8.2f ms  %7.1f ns/check  %7.1f checks/s", label, ms, nsPer, N / seconds))
end

print(string.format("[perf] nested schema vs hand-written, %d checks, Lune %s", N, _VERSION))
report("IsValid", schemaValidTime)
report("Validate", validateTime)
report("HandWritten", handTime)
print(string.format("  IsValid / hand-written time ratio: %.2fx", schemaValidTime / handTime))
print(string.format("  Validate / hand-written time ratio: %.2fx", validateTime / handTime))

assert(suite:report())
