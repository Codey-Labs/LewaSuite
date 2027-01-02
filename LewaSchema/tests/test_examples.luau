local Harness = require("./harness")
local LewaSchema = Harness.LoadMain()
local Codes = LewaSchema.Enums.Codes

local suite = Harness.suite("examples")

-- Basic checks and clear issues -------------------------------------------------

local ShopItem = LewaSchema.Object({
	Id = LewaSchema.String():min(1):pattern("^[a-z0-9_]+$"),
	Name = LewaSchema.String():min(1):max(40),
	Price = LewaSchema.Number():min(0),
	Category = LewaSchema.Choice("Weapon", "Tool", "Armor"),
	InStock = LewaSchema.Boolean():default(true),
	Tags = LewaSchema.Array(LewaSchema.String():max(24)):max(8):unique(),
	Note = LewaSchema.Nil(LewaSchema.String():max(200)),
	Discount = LewaSchema.Nil(LewaSchema.Integer():min(0):max(100)),
})

local good = ShopItem:Validate({
	Id = "iron_sword",
	Name = "Iron Sword",
	Price = 25,
	Category = "Weapon",
	Tags = { "weapon", "melee" },
})
suite:eq(good.OK, true, "ShopItem good passes")
suite:eq(good.Value.InStock, true, "ShopItem good default InStock")
suite:eq(good.Value.Note, nil, "ShopItem good Note")
suite:eq(good.Value.Discount, nil, "ShopItem good Discount")

local bad = ShopItem:Validate({
	Id = "Iron Sword",
	Name = "",
	Price = -10,
	Category = "Potion",
	Tags = { "a", "b", "c", "d", "e", "f", "g", "h", "i" },
	Extra = "unknown",
})
suite:eq(bad.OK, false, "ShopItem bad fails")
local expected = {
	{ Path = "Category", Code = Codes.NoMatch },
	{ Path = "Id", Code = Codes.PatternMismatch },
	{ Path = "Name", Code = Codes.TooSmall },
	{ Path = "Price", Code = Codes.TooSmall },
	{ Path = "Tags", Code = Codes.TooLarge },
}
suite:eq(#bad.Issues, #expected, "ShopItem bad issue count")
for i, want in ipairs(expected) do
	local issue = bad.Issues[i]
	suite:eq(issue.Path, want.Path, "ShopItem bad path " .. i)
	suite:eq(issue.Code, want.Code, "ShopItem bad code " .. i)
end
local priceIssue = bad.Issues[4]
suite:eq(priceIssue.Message, "Price must be 0 or more.", "ShopItem bad Price message")
suite:eq(priceIssue.Path, "Price", "ShopItem Price path value")
suite:eq(priceIssue.Code, Codes.TooSmall, "ShopItem Price code value")

local strictBad = ShopItem:strict():Validate({
	Id = "iron_sword",
	Name = "Iron Sword",
	Price = 25,
	Category = "Weapon",
	Tags = { "weapon" },
	Extra = "unknown",
})
suite:eq(strictBad.OK, false, "ShopItem strict reports Extra")
local sawExtra = false
for _, issue in ipairs(strictBad.Issues) do
	if issue.Path == "Extra" and issue.Code == Codes.UnknownKey then
		sawExtra = true
	end
end
suite:check(sawExtra, "ShopItem strict Extra issue")

-- Guard a remote call -----------------------------------------------------------

local BuyRequest = LewaSchema.Object({
	ItemId = LewaSchema.String():min(1),
	Count = LewaSchema.Integer():min(1):max(99):default(1),
})
local buy = BuyRequest:Validate({ ItemId = "iron_sword" })
suite:eq(buy.OK, true, "BuyRequest valid")
suite:eq(buy.Value.ItemId, "iron_sword", "BuyRequest ItemId")
suite:eq(buy.Value.Count, 1, "BuyRequest default Count")
suite:eq(BuyRequest:IsValid({ ItemId = "iron_sword" }), true, "BuyRequest IsValid true")
suite:eq(BuyRequest:IsValid({ ItemId = "iron_sword", Count = 0 }), false, "BuyRequest IsValid false")
local buyBad = BuyRequest:Validate({ ItemId = "", Count = 100 })
suite:eq(buyBad.OK, false, "BuyRequest bad fails")
suite:eq(#buyBad.Issues, 2, "BuyRequest reports both fields")
suite:eq(buyBad.Issues[1].Path, "Count", "BuyRequest Count path")
suite:eq(buyBad.Issues[1].Code, Codes.TooLarge, "BuyRequest Count code")
suite:eq(buyBad.Issues[2].Path, "ItemId", "BuyRequest ItemId path")
suite:eq(buyBad.Issues[2].Code, Codes.TooSmall, "BuyRequest ItemId code")

-- Union, tag branch, and cross-field check -------------------------------------

local Reward = LewaSchema.Union(
	LewaSchema.Object({
		Kind = LewaSchema.Literal("Coins"),
		Amount = LewaSchema.Integer():min(1),
	}),
	LewaSchema.Object({
		Kind = LewaSchema.Literal("Item"),
		ItemId = LewaSchema.String():min(1),
		Count = LewaSchema.Integer():min(1):default(1),
	})
):discriminated("Kind")

local coins = Reward:Validate({ Kind = "Coins", Amount = 50 })
suite:eq(coins.OK, true, "Reward coins pass")
local itemReward = Reward:Validate({ Kind = "Item", ItemId = "iron_sword" })
suite:eq(itemReward.OK, true, "Reward item pass")
suite:eq(itemReward.Value.Count, 1, "Reward item default Count")
local rewardBad = Reward:Validate({ Kind = "Item", ItemId = "" })
suite:eq(rewardBad.OK, false, "Reward item bad fails")
suite:eq(rewardBad.Issues[1].Path, "ItemId", "Reward branch issue path")
suite:eq(rewardBad.Issues[1].Code, Codes.TooSmall, "Reward branch issue code")
suite:eq(Reward:Validate({ Kind = "Gem", Amount = 1 }).Issues[1].Code, Codes.NoMatch, "Reward unknown tag")

local EventWindow = LewaSchema.Object({
	Start = LewaSchema.Integer(),
	Finish = LewaSchema.Integer(),
}):refine(function(value)
	return value.Finish > value.Start
end, "Finish must be after Start.")

suite:eq(EventWindow:Validate({ Start = 100, Finish = 200 }).OK, true, "EventWindow valid")
local window = EventWindow:Validate({ Start = 100, Finish = 50 })
suite:eq(window.OK, false, "EventWindow invalid")
suite:eq(window.Issues[1].Path, "", "EventWindow issue path")
suite:eq(window.Issues[1].Code, Codes.Custom, "EventWindow issue code")
suite:eq(window.Issues[1].Message, "Finish must be after Start.", "EventWindow issue message")

-- Saved data with old versions --------------------------------------------------

local PlayerData = LewaSchema.Object({
	Coins = LewaSchema.Integer():min(0),
	Gems = LewaSchema.Integer():min(0),
	Inventory = LewaSchema.Array(LewaSchema.String()):max(50),
})
	:version(2)
	:upgrade(1, function(old)
		return {
			Coins = old.Coins or 0,
			Gems = old.Gold or 0,
			Inventory = old.Items or {},
		}
	end)

local result = PlayerData:Validate({
	Version = 1,
	Coins = 120,
	Gold = 30,
	Items = { "bread" },
})
suite:eq(result.OK, true, "PlayerData old passes")
suite:eq(result.Value.Version, 2, "PlayerData old Version becomes 2")
suite:eq(result.Value.Gems, 30, "PlayerData old Gold becomes Gems")
suite:eq(result.Value.Coins, 120, "PlayerData old Coins kept")
suite:deepEq(result.Value.Inventory, { "bread" }, "PlayerData old Items become Inventory")

local oldNoVersion = PlayerData:Validate({ Coins = 5, Gold = 4, Items = {} })
suite:eq(oldNoVersion.OK, true, "PlayerData no Version passes as version 1")
suite:eq(oldNoVersion.Value.Version, 2, "PlayerData no Version becomes current")
suite:eq(oldNoVersion.Value.Gems, 4, "PlayerData no Version upgrade runs")

-- Recursive Lazy -----------------------------------------------------------------

local Category
Category = LewaSchema.Object({
	Name = LewaSchema.String():min(1),
	Children = LewaSchema.Array(LewaSchema.Lazy(function()
		return Category
	end))
		:max(16)
		:default(function()
			return {}
		end),
})

local category = Category:Validate({
	Name = "Weapons",
	Children = {
		{ Name = "Swords", Children = { { Name = "Long Swords" } } },
	},
})
suite:eq(category.OK, true, "Category recursive passes")
suite:eq(category.Value.Children[1].Name, "Swords", "Category child name")
suite:eq(category.Value.Children[1].Children[1].Name, "Long Swords", "Category grandchild name")
suite:deepEq(category.Value.Children[1].Children[1].Children, {}, "Category leaf default children")
local categoryBad = Category:Validate({
	Name = "Weapons",
	Children = {
		{ Name = "" },
	},
})
suite:eq(categoryBad.OK, false, "Category recursive bad fails")
suite:eq(categoryBad.Issues[1].Path, "Children[1].Name", "Category recursive issue path")
suite:eq(categoryBad.Issues[1].Code, Codes.TooSmall, "Category recursive issue code")

assert(suite:report())
