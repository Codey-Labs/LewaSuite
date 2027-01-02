-- Roblox Studio test module. Deploy as a ModuleScript, then call:
--   require(game:GetService("ReplicatedStorage").LewaSchemaStudioTest)()
-- It requires ReplicatedStorage.LewaSchema.
local function run(): (number, number)
	local L = require(game:GetService("ReplicatedStorage"):WaitForChild("LewaSchema"))
	local Codes = L.Enums.Codes

	local checks = 0
	local failed = 0

	local function check(condition: boolean, label: string): boolean
		checks += 1
		if not condition then
			failed += 1
			print("  FAIL: " .. label)
		end
		return condition
	end

	local function ok(schema, value, label: string)
		local result = schema:Validate(value)
		check(result.OK == true, label .. " should pass")
		return result
	end

	local function fails(schema, value, code, label: string)
		local result = schema:Validate(value)
		if result.OK then
			check(false, label .. " should fail")
			return result
		end
		local actual = result.Issues[1].Code
		check(actual == code, label .. " code: expected " .. tostring(code) .. ", got " .. tostring(actual))
		return result
	end

	print("[LewaSchema][studio] starting Roblox tests")

	check(type(L.Enums) == "table", "Enums is exported")
	check(table.isfrozen(L.Enums), "Enums is frozen")
	check(getmetatable(L.Enums) == nil, "Enums is a plain static table")
	check(L.Enums.Codes == Codes, "Enums.Codes is the code table")
	check(type(Codes) == "table", "Codes is exported")
	check(table.isfrozen(Codes), "Codes is frozen")
	local codeNames = {
		"InvalidType",
		"MissingField",
		"UnknownKey",
		"TooSmall",
		"TooLarge",
		"WrongLength",
		"NotFinite",
		"PatternMismatch",
		"InvalidFormat",
		"NotInteger",
		"NotMultiple",
		"NoMatch",
		"NotUnique",
		"NotDense",
		"Custom",
		"DefaultFailed",
		"InvalidVersion",
		"VersionTooNew",
		"UpgradeFailed",
	}
	local seenCodes = {}
	for _, name in ipairs(codeNames) do
		local code = Codes[name]
		check(code ~= nil, "code exists: " .. name)
		check(type(code) == "userdata", "code is symbol: " .. name)
		check(tostring(code) == "LewaSchema.Codes." .. name, "code tostring: " .. name)
		check(seenCodes[code] == nil, "code is unique: " .. name)
		seenCodes[code] = true
	end
	check(#codeNames == 19, "all issue codes listed")
	local sampleIssue = L.String():min(1):Validate("").Issues[1]
	check(sampleIssue.Code == Codes.TooSmall, "issue Code equals enum member")
	check(sampleIssue.Code ~= "TooSmall", "issue Code is not a string")

	-- Instance -----------------------------------------------------------------

	local part = Instance.new("Part")
	part.Name = "LewaSchemaTestPart"
	ok(L.Instance(), part, "Instance() accepts any Instance")
	ok(L.Instance(), workspace, "Instance() accepts workspace")
	ok(L.Instance("BasePart"), part, "Instance('BasePart') accepts Part")
	ok(L.Instance("BasePart"), workspace.Baseplate, "Instance('BasePart') accepts Baseplate")
	fails(L.Instance("BasePart"), workspace, Codes.InvalidType, "Instance('BasePart') rejects Workspace")
	ok(L.Instance():className("Part"), part, "className('Part') accepts Part")
	fails(L.Instance():className("Part"), workspace, Codes.InvalidType, "className('Part') rejects Workspace")
	fails(L.Instance():className("BasePart"), part, Codes.InvalidType, "className('BasePart') rejects Part")
	ok(L.Instance():isA("BasePart"):isA("Part"):isA("Instance"), part, "chained isA checks pass")
	fails(L.Instance():isA("BasePart"):isA("Model"), part, Codes.InvalidType, "chained isA catches Model")
	local badClass = L.Instance("DefinitelyNotAClass")
	local badClassResult = fails(badClass, part, Codes.InvalidType, "bad class name fails validation")
	check(#badClassResult.Issues == 1, "bad class name gives one issue")
	check(
		pcall(function()
			return badClass:Validate(part)
		end),
		"bad class name does not raise during validation"
	)
	fails(L.Instance(), 5, Codes.InvalidType, "Instance rejects number")
	check(not pcall(function()
		return L.Instance(5)
	end), "Instance non-string className raises")
	ok(L.Instance("EditableImage"):nullable(), nil, "Instance('EditableImage') builds")
	ok(L.Instance("EditableMesh"):nullable(), nil, "Instance('EditableMesh') builds")
	part:Destroy()

	-- EnumItem ------------------------------------------------------------------

	local material = L.EnumItem(Enum.Material)
	ok(material, Enum.Material.Plastic, "EnumItem(Enum.Material) accepts Plastic")
	ok(L.EnumItem(), Enum.PartType.Ball, "EnumItem() accepts any enum item")
	fails(material, Enum.PartType.Ball, Codes.InvalidType, "EnumItem(Enum.Material) rejects PartType")
	fails(material, "Plastic", Codes.InvalidType, "EnumItem rejects string")
	check(not pcall(function()
		return L.EnumItem(5)
	end), "EnumItem bad enum type raises")

	-- Vector2 -------------------------------------------------------------------

	local v2Schema = L.Vector2()
	ok(v2Schema, Vector2.new(2, 3), "Vector2 accepts Vector2")
	fails(v2Schema, Vector3.new(2, 3, 4), Codes.InvalidType, "Vector2 rejects Vector3")
	fails(v2Schema, { x = 1, y = 2 }, Codes.InvalidType, "Vector2 rejects table without coerce")
	local v2Bounds = L.Vector2():min(Vector2.new(1, 1)):max(Vector2.new(5, 5))
	ok(v2Bounds, Vector2.new(2, 3), "Vector2 vector bounds pass")
	fails(v2Bounds, Vector2.new(0.5, 2), Codes.TooSmall, "Vector2 vector min fails")
	fails(v2Bounds, Vector2.new(6, 2), Codes.TooLarge, "Vector2 vector max fails")
	local v2NumberBounds = L.Vector2():min(2):max(4)
	ok(v2NumberBounds, Vector2.new(2, 4), "Vector2 number bounds inclusive")
	fails(v2NumberBounds, Vector2.new(1, 3), Codes.TooSmall, "Vector2 number min fails")
	fails(v2NumberBounds, Vector2.new(3, 5), Codes.TooLarge, "Vector2 number max fails")
	local v2Magnitude = L.Vector2():magnitude(1, 5)
	ok(v2Magnitude, Vector2.new(3, 4), "Vector2 magnitude upper boundary")
	ok(v2Magnitude, Vector2.new(1, 0), "Vector2 magnitude lower boundary")
	fails(v2Magnitude, Vector2.new(0, 0), Codes.TooSmall, "Vector2 magnitude too small")
	fails(v2Magnitude, Vector2.new(6, 0), Codes.TooLarge, "Vector2 magnitude too large")
	ok(L.Vector2():magnitude(2), Vector2.new(2, 0), "Vector2 magnitude min only")
	local v2Coerce = L.Vector2():coerce()
	local v2Coerced = ok(v2Coerce, { x = 1, y = 2 }, "Vector2 coerce table")
	check(
		typeof(v2Coerced.Value) == "Vector2" and v2Coerced.Value.X == 1 and v2Coerced.Value.Y == 2,
		"Vector2 coerce output"
	)
	fails(v2Coerce, { x = 1 }, Codes.InvalidType, "Vector2 coerce needs y")
	fails(v2Coerce, { x = 0 / 0, y = 1 }, Codes.NotFinite, "Vector2 coerce rejects NaN")
	fails(v2Coerce, { x = math.huge, y = 1 }, Codes.NotFinite, "Vector2 coerce rejects infinity")
	check(not pcall(function()
		return L.Vector2():min(Vector3.new(1, 1, 1))
	end), "Vector2 min needs Vector2")
	check(not pcall(function()
		return L.Vector2():magnitude(3, 1)
	end), "Vector2 magnitude min above max raises")
	check(not pcall(function()
		return L.String():magnitude(1)
	end), "magnitude only Vector2/Vector3")

	-- Vector3 -------------------------------------------------------------------

	local v3Schema = L.Vector3()
	ok(v3Schema, Vector3.new(2, 3, 4), "Vector3 accepts Vector3")
	fails(v3Schema, Vector2.new(2, 3), Codes.InvalidType, "Vector3 rejects Vector2")
	local v3Bounds = L.Vector3():min(Vector3.new(0.1, 0.1, 0.1)):max(512)
	ok(v3Bounds, Vector3.new(4, 1, 4), "Vector3 bounds pass")
	fails(v3Bounds, Vector3.new(0, 1, 1), Codes.TooSmall, "Vector3 bounds too small")
	fails(v3Bounds, Vector3.new(600, 1, 1), Codes.TooLarge, "Vector3 bounds too large")
	local v3Magnitude = L.Vector3():magnitude(1, 7)
	ok(v3Magnitude, Vector3.new(2, 3, 6), "Vector3 magnitude upper boundary")
	fails(v3Magnitude, Vector3.new(0, 0, 0), Codes.TooSmall, "Vector3 magnitude too small")
	fails(v3Magnitude, Vector3.new(8, 0, 0), Codes.TooLarge, "Vector3 magnitude too large")
	local v3Coerce = L.Vector3():coerce()
	local v3Coerced = ok(v3Coerce, { x = 1, y = 2, z = 3 }, "Vector3 coerce table")
	check(typeof(v3Coerced.Value) == "Vector3" and v3Coerced.Value.Z == 3, "Vector3 coerce output")
	fails(v3Coerce, { x = 1, y = 2 }, Codes.InvalidType, "Vector3 coerce needs z")
	fails(v3Coerce, { x = 1, y = 0 / 0, z = 3 }, Codes.NotFinite, "Vector3 coerce rejects NaN")
	check(not pcall(function()
		return L.Vector3():max(Vector2.new(1, 1))
	end), "Vector3 max needs Vector3")

	-- DateTime ------------------------------------------------------------------

	local dtSchema = L.DateTime()
	local dt = DateTime.fromUnixTimestamp(1700000000)
	ok(dtSchema, dt, "DateTime accepts DateTime")
	fails(dtSchema, 1700000000, Codes.InvalidType, "DateTime rejects number without coerce")
	fails(dtSchema, "2027-01-01T00:00:00Z", Codes.InvalidType, "DateTime rejects string without coerce")
	local dtCoerce = L.DateTime():coerce()
	local fromNumber = ok(dtCoerce, 1700000000, "DateTime coerce unix seconds")
	check(
		typeof(fromNumber.Value) == "DateTime" and fromNumber.Value.UnixTimestamp == 1700000000,
		"DateTime coerce number output"
	)
	local fromIso = ok(dtCoerce, "2027-01-01T00:00:00Z", "DateTime coerce ISO string")
	check(typeof(fromIso.Value) == "DateTime", "DateTime coerce ISO output")
	check(fromIso.Value:ToIsoDate() == "2027-01-01T00:00:00Z", "DateTime coerce ISO value")
	fails(dtCoerce, "not a date", Codes.InvalidType, "DateTime coerce rejects bad string")
	fails(dtCoerce, 0 / 0, Codes.InvalidType, "DateTime coerce rejects NaN")
	local dtBounds = L.DateTime():min(1700000000):max(1800000000)
	ok(dtBounds, DateTime.fromUnixTimestamp(1700000000), "DateTime min boundary")
	ok(dtBounds, DateTime.fromUnixTimestamp(1800000000), "DateTime max boundary")
	fails(dtBounds, DateTime.fromUnixTimestamp(1699999999), Codes.TooSmall, "DateTime too small")
	fails(dtBounds, DateTime.fromUnixTimestamp(1800000001), Codes.TooLarge, "DateTime too large")
	check(not pcall(function()
		return L.DateTime():min(0 / 0)
	end), "DateTime NaN bound raises")

	-- NumberRange ---------------------------------------------------------------

	local rangeSchema = L.NumberRange():min(0):max(10)
	ok(rangeSchema, NumberRange.new(0, 10), "NumberRange bounds pass")
	fails(rangeSchema, NumberRange.new(-1, 5), Codes.TooSmall, "NumberRange min fails")
	fails(rangeSchema, NumberRange.new(5, 11), Codes.TooLarge, "NumberRange max fails")
	fails(L.NumberRange(), "x", Codes.InvalidType, "NumberRange rejects string")
	check(not pcall(function()
		return L.NumberRange():min(5):max(2)
	end), "NumberRange min above max raises")
	local rangeMessage = rangeSchema:Validate(NumberRange.new(-1, 5))
	check(rangeMessage.Issues[1].Message == "Value.Min must be at least 0.", "NumberRange min message")

	-- NumberSequence ------------------------------------------------------------

	local seqSchema = L.NumberSequence():min(0):max(1)
	ok(
		seqSchema,
		NumberSequence.new({
			NumberSequenceKeypoint.new(0, 1),
			NumberSequenceKeypoint.new(1, 0),
		}),
		"NumberSequence bounds pass"
	)
	fails(seqSchema, NumberSequence.new(-0.5), Codes.TooSmall, "NumberSequence min fails")
	fails(seqSchema, NumberSequence.new(2), Codes.TooLarge, "NumberSequence max fails")
	fails(L.NumberSequence(), "x", Codes.InvalidType, "NumberSequence rejects string")
	check(not pcall(function()
		return L.NumberSequence():min(2):max(1)
	end), "NumberSequence min above max raises")

	-- TweenInfo -----------------------------------------------------------------

	local tweenSchema = L.TweenInfo():time(0.5, 2)
	ok(tweenSchema, TweenInfo.new(1), "TweenInfo time pass")
	fails(tweenSchema, TweenInfo.new(0.1), Codes.TooSmall, "TweenInfo time too small")
	fails(tweenSchema, TweenInfo.new(3), Codes.TooLarge, "TweenInfo time too large")
	fails(L.TweenInfo(), "x", Codes.InvalidType, "TweenInfo rejects string")
	ok(L.TweenInfo():time(1), TweenInfo.new(1), "TweenInfo min only bound")
	fails(L.TweenInfo():time(1), TweenInfo.new(0.5), Codes.TooSmall, "TweenInfo min only fails")
	check(not pcall(function()
		return L.TweenInfo():time(2, 1)
	end), "TweenInfo min above max raises")
	check(not pcall(function()
		return L.TweenInfo():time(-1)
	end), "TweenInfo negative time raises")

	-- Special-method types without extra methods --------------------------------

	ok(L.CFrame(), CFrame.new(1, 2, 3), "CFrame accepts CFrame")
	fails(L.CFrame(), 5, Codes.InvalidType, "CFrame rejects number")
	ok(L.Color3(), Color3.fromRGB(255, 200, 0), "Color3 accepts Color3")
	fails(L.Color3(), "red", Codes.InvalidType, "Color3 rejects string")
	ok(L.UDim(), UDim.new(1, 0), "UDim accepts UDim")
	fails(L.UDim(), 1, Codes.InvalidType, "UDim rejects number")
	ok(L.UDim2(), UDim2.new(1, 0, 1, 0), "UDim2 accepts UDim2")
	fails(L.UDim2(), 1, Codes.InvalidType, "UDim2 rejects number")
	ok(L.BrickColor(), BrickColor.new("Bright red"), "BrickColor accepts BrickColor")
	fails(L.BrickColor(), "Bright red", Codes.InvalidType, "BrickColor rejects string")
	check(not pcall(function()
		return L.CFrame():min(1)
	end), "CFrame has no min")

	-- Type-only schemas ---------------------------------------------------------

	local collectionService = game:GetService("CollectionService")
	local collection = collectionService:CreateCollection("LewaSchemaProbe")

	local rayProbePart = Instance.new("Part")
	rayProbePart.Name = "LewaSchemaRayProbe"
	rayProbePart.Anchored = true
	rayProbePart.CanCollide = false
	rayProbePart.Size = Vector3.new(4, 4, 4)
	rayProbePart.Position = Vector3.new(0, 500, 0)
	rayProbePart.Parent = workspace
	local raycastResult = workspace:Raycast(Vector3.new(0, 600, 0), Vector3.new(0, -200, 0))
	rayProbePart:Destroy()
	check(raycastResult ~= nil, "RaycastResult probe value exists")

	local signal = workspace.Changed
	local connection = signal:Connect(function() end)

	local typeSamples = {
		{ "Ray", L.Ray(), Ray.new(Vector3.zero, Vector3.new(0, 0, 1)) },
		{ "Rect", L.Rect(), Rect.new(0, 0, 100, 50) },
		{ "Region3", L.Region3(), Region3.new(Vector3.zero, Vector3.new(4, 4, 4)) },
		{ "Region3int16", L.Region3int16(), Region3int16.new(Vector3int16.new(0, 0, 0), Vector3int16.new(1, 1, 1)) },
		{ "Vector2int16", L.Vector2int16(), Vector2int16.new(1, 2) },
		{ "Vector3int16", L.Vector3int16(), Vector3int16.new(1, 2, 3) },
		{ "PathWaypoint", L.PathWaypoint(), PathWaypoint.new(Vector3.zero, Enum.PathWaypointAction.Walk) },
		{ "Path2DControlPoint", L.Path2DControlPoint(), Path2DControlPoint.new() },
		{ "ColorSequence", L.ColorSequence(), ColorSequence.new(Color3.new(1, 0, 0)) },
		{ "ColorSequenceKeypoint", L.ColorSequenceKeypoint(), ColorSequenceKeypoint.new(0, Color3.new(1, 0, 0)) },
		{ "Font", L.Font(), Font.new("rbxasset://fonts/families/SourceSansPro.json") },
		{ "PhysicalProperties", L.PhysicalProperties(), PhysicalProperties.new(Enum.Material.Plastic) },
		{ "Axes", L.Axes(), Axes.new(Enum.Axis.X) },
		{ "Faces", L.Faces(), Faces.new(Enum.NormalId.Top) },
		{ "NumberSequenceKeypoint", L.NumberSequenceKeypoint(), NumberSequenceKeypoint.new(0, 1) },
		{ "FloatCurveKey", L.FloatCurveKey(), FloatCurveKey.new(0, 1, Enum.KeyInterpolationMode.Linear) },
		{
			"RotationCurveKey",
			L.RotationCurveKey(),
			RotationCurveKey.new(0, CFrame.new(), Enum.KeyInterpolationMode.Linear),
		},
		{ "ValueCurveKey", L.ValueCurveKey(), ValueCurveKey.new(0, 1, Enum.KeyInterpolationMode.Linear) },
		{ "Random", L.Random(), Random.new(1) },
		{ "OverlapParams", L.OverlapParams(), OverlapParams.new() },
		{ "RaycastParams", L.RaycastParams(), RaycastParams.new() },
		{ "RaycastResult", L.RaycastResult(), raycastResult },
		{ "RBXScriptSignal", L.RBXScriptSignal(), signal },
		{ "RBXScriptConnection", L.RBXScriptConnection(), connection },
		{ "AdReward", L.AdReward(), game:GetService("AdService"):CreateAdRewardFromDevProductId(123456) },
		{ "CatalogSearchParams", L.CatalogSearchParams(), CatalogSearchParams.new() },
		{ "Collection", L.Collection(), collection },
		{ "Content", L.Content(), Content.fromUri("rbxassetid://1") },
		{
			"DockWidgetPluginGuiInfo",
			L.DockWidgetPluginGuiInfo(),
			DockWidgetPluginGuiInfo.new(Enum.InitialDockState.Float, true, false, 200, 300, 150, 150),
		},
		{ "Enum", L.Enum(), Enum.Material },
		{ "InstanceHandle", L.InstanceHandle(), InstanceHandle.new(workspace) },
		{ "SecurityCapabilities", L.SecurityCapabilities(), SecurityCapabilities.new() },
		{ "SharedTable", L.SharedTable(), SharedTable.new() },
		{ "User", L.User(), User.fromId(1) },
	}

	for _, sample in ipairs(typeSamples) do
		local name: string = sample[1]
		local schema = sample[2]
		local value = sample[3]
		check(L[name] ~= nil, name .. " is exported")
		check(typeof(schema) == "table", name .. " builds a schema")
		check(schema:IsValid(value) == true, name .. " accepts a valid value")
		check(not schema:IsValid(0), name .. " rejects a number")
		check(not schema:IsValid("wrong"), name .. " rejects a string")
		check(not schema:IsValid(nil), name .. " rejects nil")
		check(schema:nullable():IsValid(nil), name .. " nullable accepts nil")
		check(schema:IsValid(value) == true, name .. " accepts valid value again")
	end

	connection:Disconnect()
	pcall(function()
		collection:Destroy()
	end)

	-- Secret --------------------------------------------------------------------

	local secretSchema = L.Secret()
	fails(secretSchema, 0, Codes.InvalidType, "Secret rejects number")
	fails(secretSchema, "secret", Codes.InvalidType, "Secret rejects string")
	local secretOk, secretValue = pcall(function()
		return game:GetService("HttpService"):GetSecret("LewaSchemaProbe")
	end)
	if secretOk then
		ok(secretSchema, secretValue, "Secret accepts HttpService:GetSecret value")
		check(typeof(secretValue) == "Secret", "Secret valid typeof")
	else
		print("[LewaSchema][studio] Secret valid value skipped: " .. tostring(secretValue))
	end

	-- DataType fallback ---------------------------------------------------------

	local DataType = L.DataType
	local stringType = DataType("string")
	ok(stringType, "text", "DataType('string') accepts string")
	fails(stringType, 5, Codes.InvalidType, "DataType('string') rejects number")
	ok(DataType("Enums"), Enum, "DataType('Enums') accepts the Enum root")
	fails(DataType("Enums"), {}, Codes.InvalidType, "DataType('Enums') rejects a table")
	fails(DataType("definitelyNotAType"), "anything", Codes.InvalidType, "DataType unknown name rejects values")
	check(
		pcall(function()
			return DataType("definitelyNotAType"):Validate(5)
		end),
		"DataType unknown name does not raise"
	)

	-- Roblox's vector.create returns a Vector3, whose typeof is Vector3, so a
	-- Roblox script cannot make a value with typeof "vector". The Lune tests
	-- cover DataType("vector") with a real Lune vector value.
	fails(DataType("vector"), Vector3.new(1, 2, 3), Codes.InvalidType, "DataType('vector') rejects Vector3")
	print("[LewaSchema][studio] DataType('vector') valid value is Lune-only; Studio covers rejection")

	local userdataOk, userdataValue = pcall(function()
		return newproxy(true)
	end)
	if userdataOk then
		ok(DataType("userdata"), userdataValue, "DataType('userdata') accepts userdata")
		fails(DataType("userdata"), "text", Codes.InvalidType, "DataType('userdata') rejects string")
	else
		print("[LewaSchema][studio] DataType('userdata') skipped: newproxy unavailable")
	end

	check(not pcall(function()
		return L.String():isA("Part")
	end), "isA only Instance")
	check(not pcall(function()
		return L.String():className("Part")
	end), "className only Instance")
	check(not pcall(function()
		return L.NumberRange():magnitude(1)
	end), "magnitude only Vector2/Vector3")
	check(not pcall(function()
		return L.Vector2():time(1)
	end), "time only TweenInfo")

	-- Plan Roblox example -------------------------------------------------------

	local SpawnConfig = L.Object({
		Spawn = L.CFrame(),
		Size = L.Vector3():min(0.1):max(512),
		Tint = L.Color3(),
		Range = L.NumberRange():min(0):max(500),
		Fade = L.NumberSequence():min(0):max(1),
		Duration = L.TweenInfo():time(0.1, 10),
		LabelFont = L.Font(),
		Allowed = L.Array(L.Instance("Player")):max(8),
		Material = L.EnumItem(Enum.Material),
		Expires = L.Nil(L.DateTime():coerce():min(1700000000)),
		Thumbnail = L.Nil(L.Content()),
		Payload = L.Buffer():max(4096),
		Bed = L.PhysicalProperties(),
		Surface = L.Faces(),
		Grip = L.Axes(),
		Edge = L.Rect(),
		Probe = L.Ray(),
		Area = L.Region3(),
	})
	local spawnResult = SpawnConfig:Validate({
		Spawn = CFrame.new(0, 5, 0),
		Size = Vector3.new(4, 1, 4),
		Tint = Color3.fromRGB(255, 200, 0),
		Range = NumberRange.new(10, 100),
		Fade = NumberSequence.new({
			NumberSequenceKeypoint.new(0, 1),
			NumberSequenceKeypoint.new(1, 0),
		}),
		Duration = TweenInfo.new(0.5),
		LabelFont = Font.fromEnum(Enum.Font.Gotham),
		Allowed = {},
		Material = Enum.Material.Plastic,
		Expires = "2027-01-01T00:00:00Z",
		Payload = buffer.fromstring("ok"),
		Bed = PhysicalProperties.new(Enum.Material.Plastic),
		Surface = Faces.new(Enum.NormalId.Top),
		Grip = Axes.new(Enum.Axis.X),
		Edge = Rect.new(0, 0, 100, 50),
		Probe = Ray.new(Vector3.zero, Vector3.new(0, 0, 1)),
		Area = Region3.new(Vector3.zero, Vector3.new(4, 4, 4)),
	})
	check(spawnResult.OK == true, "SpawnConfig example passes")
	if spawnResult.OK then
		check(spawnResult.Value.Expires:ToIsoDate() == "2027-01-01T00:00:00Z", "SpawnConfig Expires ISO date")
	end

	print(string.format("[LewaSchema][studio] %d checks, %d passed, %d failed", checks, checks - failed, failed))
	return checks, failed
end

return run
