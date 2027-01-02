--!strict
--!optimize 2
-- Pure Set-Cookie parsing, date parsing, and cookie matching.

local Types = require(script.Parent.Parent.Types)

export type ParsedCookie = {
	Cookie: Types.Cookie,
	Delete: boolean,
}

local MONTHS: { [string]: number } = {
	jan = 1,
	feb = 2,
	mar = 3,
	apr = 4,
	may = 5,
	jun = 6,
	jul = 7,
	aug = 8,
	sep = 9,
	oct = 10,
	nov = 11,
	dec = 12,
}
local MONTH_DAYS = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 }

local stringFind = string.find
local stringLower = string.lower
local stringMatch = string.match
local stringSub = string.sub
local tableConcat = table.concat
local tableCreate = table.create
local tableRemove = table.remove
local tableSort = table.sort

local function isControl(text: string): boolean
	return stringFind(text, "[%z\1-\31\127]") ~= nil
end

local function isLeapYear(year: number): boolean
	return (year % 4 == 0 and year % 100 ~= 0) or year % 400 == 0
end

local function daysInMonth(month: number, year: number): number
	if month == 2 and isLeapYear(year) then
		return 29
	end
	return MONTH_DAYS[month]
end

-- Days since 1970-01-01 for a proleptic Gregorian date.
local function daysFromCivil(year: number, month: number, day: number): number
	local y = year - (if month <= 2 then 1 else 0)
	local era = math.floor(y / 400)
	local yoe = y - era * 400
	local mp = month + (if month > 2 then -3 else 9)
	local doy = math.floor((153 * mp + 2) / 5) + day - 1
	local doe = yoe * 365 + math.floor(yoe / 4) - math.floor(yoe / 100) + doy
	return era * 146097 + doe - 719468
end

local function ParseHttpDate(text: string): number?
	if type(text) ~= "string" then
		return nil
	end
	local weekday, dayText, monthText, yearText, hourText, minuteText, secondText =
		stringMatch(text, "^(%a%a%a), (%d%d?) (%a%a%a) (%d%d%d%d) (%d%d):(%d%d):(%d%d) GMT$")
	if weekday == nil then
		return nil
	end
	local month = MONTHS[stringLower(monthText :: string)]
	if month == nil then
		return nil
	end
	local day = tonumber(dayText :: string) :: number
	local year = tonumber(yearText :: string) :: number
	local hour = tonumber(hourText :: string) :: number
	local minute = tonumber(minuteText :: string) :: number
	local second = tonumber(secondText :: string) :: number
	if year < 1970 or hour > 23 or minute > 59 or second > 59 then
		return nil
	end
	if day < 1 or day > daysInMonth(month, year) then
		return nil
	end
	return daysFromCivil(year, month, day) * 86400 + hour * 3600 + minute * 60 + second
end

local function defaultPath(requestPath: string): string
	if requestPath == "" or stringSub(requestPath, 1, 1) ~= "/" then
		return "/"
	end
	local lastSlash = 0
	for i = #requestPath, 1, -1 do
		if stringSub(requestPath, i, i) == "/" then
			lastSlash = i
			break
		end
	end
	if lastSlash <= 1 then
		return "/"
	end
	return stringSub(requestPath, 1, lastSlash - 1)
end

local function splitCookieHeader(header: string): { string }
	local segments: { string } = {}
	local start = 1
	local searchFrom = 1
	while true do
		local comma = stringFind(header, ",", searchFrom, true)
		if comma == nil then
			break
		end
		local semicolon = stringFind(header, ";", comma + 1, true)
		local segmentEnd = if semicolon ~= nil then semicolon - 1 else #header
		local afterComma = stringSub(header, comma + 1, segmentEnd)
		if stringFind(afterComma, "=", 1, true) ~= nil then
			local piece = stringMatch(stringSub(header, start, comma - 1), "^%s*(.-)%s*$")
			if piece ~= nil and piece ~= "" then
				segments[#segments + 1] = piece
			end
			start = comma + 1
		end
		searchFrom = comma + 1
	end
	local last = stringMatch(stringSub(header, start), "^%s*(.-)%s*$")
	if last ~= nil and last ~= "" then
		segments[#segments + 1] = last
	end
	return segments
end

local function ParseSetCookie(header: string, host: string, path: string, nowEpoch: number): { ParsedCookie }
	local parsed: { ParsedCookie } = {}
	if type(header) ~= "string" then
		return parsed
	end
	local requestHost = stringLower(host)
	local segments = splitCookieHeader(header)
	for s = 1, #segments do
		local segment = segments[s]
		local parts: { string } = {}
		local partStart = 1
		while true do
			local semi = stringFind(segment, ";", partStart, true)
			if semi == nil then
				parts[#parts + 1] = stringSub(segment, partStart)
				break
			end
			parts[#parts + 1] = stringSub(segment, partStart, semi - 1)
			partStart = semi + 1
		end
		local first = parts[1]
		local equals = stringFind(first, "=", 1, true)
		if equals ~= nil then
			local name = stringMatch(stringSub(first, 1, equals - 1), "^%s*(.-)%s*$") or ""
			local value = stringMatch(stringSub(first, equals + 1), "^%s*(.-)%s*$") or ""
			if name ~= "" and not isControl(name) and stringFind(name, "[%s;=,]") == nil and not isControl(value) then
				local attrPath: string? = nil
				local attrDomain: string? = nil
				local hasDomain = false
				local expiresAt: number? = nil
				local hasExpires = false
				local maxAge: number? = nil
				local hasMaxAge = false
				local secure = false
				local httpOnly = false

				for i = 2, #parts do
					local attr = stringMatch(parts[i], "^%s*(.-)%s*$") or ""
					if attr ~= "" then
						local eq = stringFind(attr, "=", 1, true)
						local key = if eq ~= nil
							then stringMatch(stringSub(attr, 1, eq - 1), "^%s*(.-)%s*$") or ""
							else attr
						local val = if eq ~= nil then stringMatch(stringSub(attr, eq + 1), "^%s*(.-)%s*$") or "" else ""
						local lowerKey = stringLower(key)
						if lowerKey == "path" then
							if stringSub(val, 1, 1) == "/" then
								attrPath = val
							end
						elseif lowerKey == "domain" then
							hasDomain = true
							local cleaned = stringLower(val)
							if stringSub(cleaned, 1, 1) == "." then
								cleaned = stringSub(cleaned, 2)
							end
							attrDomain = cleaned
						elseif lowerKey == "expires" then
							local epoch = ParseHttpDate(val)
							if epoch ~= nil then
								expiresAt = epoch
								hasExpires = true
							end
						elseif lowerKey == "max-age" then
							local numberText = stringMatch(val, "^[+-]?%d+$")
							if numberText ~= nil then
								local seconds = tonumber(numberText) :: number
								maxAge = seconds
								hasMaxAge = true
							end
						elseif lowerKey == "secure" then
							secure = true
						elseif lowerKey == "httponly" then
							httpOnly = true
						end
					end
				end

				local domain = requestHost
				local hostOnly = true
				local domainOk = true
				if hasDomain then
					local candidate = attrDomain or ""
					if candidate == "" or isControl(candidate) then
						domainOk = false
					elseif
						requestHost ~= candidate and stringSub(requestHost, -(#candidate + 1)) ~= "." .. candidate
					then
						domainOk = false
					else
						domain = candidate
						hostOnly = false
					end
				end

				if domainOk then
					local cookiePath = attrPath or defaultPath(path)
					local delete = false
					local finalExpires: number? = nil
					if hasMaxAge and maxAge ~= nil then
						if maxAge <= 0 then
							delete = true
							finalExpires = nowEpoch
						else
							finalExpires = nowEpoch + maxAge
						end
					elseif hasExpires and expiresAt ~= nil then
						if expiresAt <= nowEpoch then
							delete = true
							finalExpires = expiresAt
						else
							finalExpires = expiresAt
						end
					end
					local cookie: Types.Cookie = {
						Name = name,
						Value = value,
						Domain = domain,
						HostOnly = hostOnly,
						Path = cookiePath,
						Secure = secure,
						HttpOnly = httpOnly,
						ExpiresAt = finalExpires,
					}
					parsed[#parsed + 1] = { Cookie = cookie, Delete = delete }
				end
			end
		end
	end
	return parsed
end

local function domainMatches(cookie: Types.Cookie, host: string): boolean
	if cookie.HostOnly then
		return cookie.Domain == host
	end
	return host == cookie.Domain or stringSub(host, -(#cookie.Domain + 1)) == "." .. cookie.Domain
end

local function pathMatches(cookiePath: string, requestPath: string): boolean
	if requestPath == cookiePath then
		return true
	end
	if #requestPath > #cookiePath and stringSub(requestPath, 1, #cookiePath) == cookiePath then
		if stringSub(cookiePath, -1) == "/" then
			return true
		end
		return stringSub(requestPath, #cookiePath + 1, #cookiePath + 1) == "/"
	end
	return false
end

local function BuildHeader(cookies: { Types.Cookie }, host: string, path: string, nowEpoch: number): string?
	local lowerHost = stringLower(host)
	local matches: { { Cookie: Types.Cookie, Index: number } } = {}
	for i = 1, #cookies do
		local cookie = cookies[i]
		if cookie.ExpiresAt == nil or cookie.ExpiresAt > nowEpoch then
			if domainMatches(cookie, lowerHost) and pathMatches(cookie.Path, path) then
				matches[#matches + 1] = { Cookie = cookie, Index = i }
			end
		end
	end
	if #matches == 0 then
		return nil
	end
	tableSort(matches, function(a, b): boolean
		local aLen = #a.Cookie.Path
		local bLen = #b.Cookie.Path
		if aLen ~= bLen then
			return aLen > bLen
		end
		return a.Index < b.Index
	end)
	local parts = tableCreate(#matches)
	for i = 1, #matches do
		local cookie = matches[i].Cookie
		parts[i] = cookie.Name .. "=" .. cookie.Value
	end
	return tableConcat(parts, "; ")
end

return table.freeze({
	ParseHttpDate = ParseHttpDate,
	ParseSetCookie = ParseSetCookie,
	BuildHeader = BuildHeader,
})
