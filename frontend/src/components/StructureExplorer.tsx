import { useMemo, useState } from "react";
import { GraphNode, GraphPayload } from "../api";
import { FileCodeIcon, FolderIcon, SearchIcon } from "./Icons";

interface Props {
  data: GraphPayload;
  files: GraphNode[];
  onInspectRelationships: (nodeId: string) => void;
  onOpenCode: (filePath: string) => void;
}

interface TreeNode {
  name: string;
  fullPath: string;
  isDir: boolean;
  children: TreeNode[];
  moduleNode?: GraphNode;
  fileCount: number;
}

function buildFileTree(nodes: GraphNode[]): TreeNode[] {
  const root: Map<string, TreeNode> = new Map();

  function ensureDir(map: Map<string, TreeNode>, name: string, fullPath: string): TreeNode {
    const existing = map.get(name);
    if (existing) return existing;
    const dir: TreeNode = {
      name,
      fullPath,
      isDir: true,
      children: [],
      fileCount: 0,
    };
    map.set(name, dir);
    return dir;
  }

  for (const mod of nodes) {
    if (!mod.is_internal || !mod.file_path) continue;
    const pathStr = mod.file_path;
    const parts = pathStr.split("/").filter(Boolean);
    if (parts.length === 0) continue;

    let currentMap = root;
    let builtPath = "";
    const ancestors: TreeNode[] = [];

    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      builtPath = builtPath ? `${builtPath}/${part}` : part;
      const isLeaf = i === parts.length - 1;

      if (isLeaf) {
        currentMap.set(`file:${builtPath}`, {
          name: part,
          fullPath: pathStr,
          isDir: false,
          children: [],
          moduleNode: mod,
          fileCount: 1,
        });
        for (const anc of ancestors) anc.fileCount += 1;
      } else {
        const dir = ensureDir(currentMap, `dir:${part}`, builtPath);
        dir.name = part;
        ancestors.push(dir);
        let childMap = (dir as TreeNode & { _map?: Map<string, TreeNode> })._map;
        if (!childMap) {
          childMap = new Map();
          (dir as TreeNode & { _map?: Map<string, TreeNode> })._map = childMap;
        }
        currentMap = childMap;
      }
    }
  }

  function materialize(map: Map<string, TreeNode>): TreeNode[] {
    const items = Array.from(map.values()).map((node) => {
      const internal = node as TreeNode & { _map?: Map<string, TreeNode> };
      const children = internal._map ? materialize(internal._map) : [];
      return {
        name: node.name,
        fullPath: node.fullPath,
        isDir: node.isDir,
        children,
        moduleNode: node.moduleNode,
        fileCount: node.fileCount,
      };
    });
    return items.sort((a, b) => {
      if (a.isDir !== b.isDir) return a.isDir ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
  }

  return materialize(root);
}

export function StructureExplorer({ data, files: internalNodes, onInspectRelationships, onOpenCode }: Props) {
  const [filter, setFilter] = useState("");

  const [selectedPath, setSelectedPath] = useState<string | null>(null);

  const inventory = useMemo(() => new Map(data.coverage?.files.map((file) => [file.path, file])), [data.coverage]);
  const selected = inventory.get(selectedPath ?? "");
  const mapped = !selected || selected.analyzed;

  const filteredNodes = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return internalNodes;
    return internalNodes.filter(
      (n) => (n.file_path || "").toLowerCase().includes(q) || n.name.toLowerCase().includes(q),
    );
  }, [internalNodes, filter]);

  const tree = useMemo(() => buildFileTree(filteredNodes), [filteredNodes]);
  const [expanded, setExpanded] = useState(
    () => new Set(tree.filter((item) => item.isDir).map((item) => item.fullPath)),
  );

  const edgeCounts = useMemo(() => {
    const out = new Map<string, number>();
    const inc = new Map<string, number>();
    for (const e of data.graph.edges) {
      out.set(e.source_id, (out.get(e.source_id) || 0) + 1);
      inc.set(e.target_id, (inc.get(e.target_id) || 0) + 1);
    }
    return { out, inc };
  }, [data.graph.edges]);

  const selectedModule = useMemo(() => {
    if (!selectedPath) return null;
    return internalNodes.find((n) => (n.file_path || `${n.name.replace(/\./g, "/")}.py`) === selectedPath) || null;
  }, [internalNodes, selectedPath]);

  const cycleSet = useMemo(() => {
    const s = new Set<string>();
    for (const c of data.cyclic_components) {
      for (const id of c.nodes) s.add(id);
    }
    return s;
  }, [data.cyclic_components]);

  function toggleDir(path: string) {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  }

  function expandAll(nodes = tree) {
    const all = new Set<string>();
    function walk(list: TreeNode[]) {
      for (const item of list) {
        if (item.isDir) {
          all.add(item.fullPath);
          walk(item.children);
        }
      }
    }
    walk(nodes);
    setExpanded(all);
  }

  function renderNodes(list: TreeNode[], depth = 0) {
    return list.map((item) => {
      if (item.isDir) {
        const isOpen = expanded.has(item.fullPath);
        return (
          <div key={`d-${item.fullPath}`}>
            <button
              type="button"
              aria-expanded={isOpen}
              className="tree-row dir"
              style={{ paddingLeft: `${12 + depth * 18}px` }}
              onClick={() => toggleDir(item.fullPath)}
            >
              <span className="tree-caret">{isOpen ? "▾" : "▸"}</span>
              <FolderIcon size={15} />
              <span className="tree-name">{item.name}</span>
              <span className="tree-meta muted">{item.fileCount}</span>
            </button>
            {isOpen && <div>{renderNodes(item.children, depth + 1)}</div>}
          </div>
        );
      }

      const mod = item.moduleNode!;
      const file = inventory.get(item.fullPath);
      const isSelected = selectedPath === item.fullPath;
      const inCycle = cycleSet.has(mod.node_id);
      const outCount = edgeCounts.out.get(mod.node_id) || 0;
      const inCount = edgeCounts.inc.get(mod.node_id) || 0;

      return (
        <button
          key={`f-${item.fullPath}`}
          type="button"
          className={`tree-row file ${isSelected ? "selected" : ""}`}
          style={{ paddingLeft: `${26 + depth * 18}px` }}
          onClick={() => setSelectedPath(item.fullPath)}
        >
          <FileCodeIcon size={14} />
          <span className="tree-name mono">{item.name}</span>
          {inCycle && <span className="pill danger">cycle</span>}
          <span className="tree-meta muted mono">
            {file && !file.analyzed ? (file.indexed ? file.language : "Skipped") : inCount + "← · →" + outCount}
          </span>
        </button>
      );
    });
  }

  return (
    <div className="split-panel">
      <div className="glass-panel">
        <div className="panel-toolbar">
          <div className="search-inline grow">
            <SearchIcon size={15} />
            <input
              placeholder="Filter files or modules..."
              value={filter}
              onChange={(e) => {
                const text = e.target.value;
                setFilter(text);
                if (text.trim()) expandAll(buildFileTree(internalNodes));
              }}
            />
          </div>
          <button type="button" className="subtle-btn small" onClick={() => expandAll()}>
            Expand All
          </button>
          <button type="button" className="subtle-btn small" onClick={() => setExpanded(new Set())}>
            Collapse
          </button>
        </div>

        <div className="tree-scroll">
          {tree.length === 0 ? (
            <div className="empty-inline">
              <strong>No matching files</strong>
              <p className="muted small">Adjust your filter to see files.</p>
            </div>
          ) : (
            renderNodes(tree)
          )}
        </div>
      </div>

      <div className="glass-panel detail-pane" key={selectedPath}>
        {!selectedModule ? (
          <div className="empty-inline tall">
            <FolderIcon size={24} />
            <strong>Select a file or module</strong>
            <p className="muted small">Choose a file from the tree to see its indexing status and dependencies.</p>
          </div>
        ) : (
          <div className="stack-md">
            <div className="row-wrap">
              <span className="pill info">{selectedModule.dependency_kind}</span>
              {cycleSet.has(selectedModule.node_id) && <span className="pill danger">In Cycle</span>}
              {selectedModule.language && (
                <span className="pill neutral">{selected?.language ?? selectedModule.language}</span>
              )}
            </div>

            <div>
              <h3 className="mono break">{selectedModule.name}</h3>
              {selectedModule.file_path && selectedModule.name !== selectedModule.file_path && (
                <p className="muted mono small break">{selectedModule.file_path}</p>
              )}
            </div>

            {selected && (
              <p className="muted small break">
                {selected.size.toLocaleString()} bytes ·{" "}
                {selected.reason ?? (mapped ? "Imports checked" : "Text search only")}
                {selected.redacted && " · Possible credentials redacted"}
                {selected.language === "Jupyter" && " · Cell source only, outputs excluded"}
              </p>
            )}
            {mapped && (
              <div className="mini-stat-grid">
                <div className="mini-stat">
                  <span className="muted small">Imports</span>
                  <strong>{edgeCounts.out.get(selectedModule.node_id) || 0}</strong>
                </div>
                <div className="mini-stat">
                  <span className="muted small">Imported By</span>
                  <strong>{edgeCounts.inc.get(selectedModule.node_id) || 0}</strong>
                </div>
              </div>
            )}

            <div className="stack-sm">
              {mapped && (
                <button
                  type="button"
                  className="primary-btn compact full"
                  onClick={() => onInspectRelationships(selectedModule.node_id)}
                >
                  Inspect dependencies
                </button>
              )}
              {selected?.indexed !== false && selectedModule.file_path && (
                <button
                  type="button"
                  className="subtle-btn full"
                  onClick={() => onOpenCode(selectedModule.file_path!)}
                >
                  Open code
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
