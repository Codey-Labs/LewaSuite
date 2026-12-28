--!strict
--////////////////////////////////////////////////////////////////////
-- Autograd.Graph  topological sort and traversal
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)

local Graph = {}

function Graph.TopoSort(root: Types.Tensor): {Types.Tensor}
    local order = {}
    local visited: {[Types.Tensor]: boolean} = {}
    local function dfs(node: Types.Tensor)
        if visited[node] then return end
        visited[node]=true
        if node._children then
            for _,child in ipairs(node._children) do
                dfs(child)
            end
        end
        table.insert(order, node)
    end
    dfs(root)
    -- order currently leaves first? We visited root then children recursively, but we inserted after children, so leaves first, root last.
    -- For backward we need reverse: root first, then propagate backwards.
    -- So order is already from leaves to root? Let's check.
    -- Actually dfs(root) will visit children before inserting root, so order = leaves,...,root
    -- Reverse for backward: root first
    local n = #order
    for i=1, math.floor(n/2) do order[i], order[n-i+1] = order[n-i+1], order[i] end
    return order
end

return Graph
