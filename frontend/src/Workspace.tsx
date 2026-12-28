import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Routes,
  Route,
  Link,
  NavLink,
  Navigate,
  useLocation,
} from "react-router-dom";
import {
  LayoutDashboard,
  Disc3,
  Workflow,
  ChartNoAxesCombined,
  Settings2,
  Database,
} from "lucide-react";
import { api } from "./api/client";
import { BrandLockup } from "./components/BrandLogo";
import Guide from "./components/Guide";
import Dashboard from "./pages/Dashboard";
import Wafers from "./pages/Wafers";
import Sessions from "./pages/Sessions";
import Performance from "./pages/Performance";
import Settings from "./pages/Settings";
const links = [
  ["/dashboard", LayoutDashboard, "Dashboard"],
  ["/wafers", Disc3, "Wafer Analysis"],
  ["/sessions", Workflow, "Troubleshooting"],
  ["/performance", ChartNoAxesCombined, "Performance"],
  ["/settings", Settings2, "Settings"],
] as const;
export default function Workspace() {
  const h = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 30000,
  });
  const loc = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [loc.pathname, loc.search]);
  const page = links.find(([path]) => path === loc.pathname) ?? links[0];
  return (
    <>
      <aside>
        <Link to="/" className="brand-link" aria-label="FabCheck 소개">
          <BrandLockup size={36} variant="badge" />
        </Link>
        <small>WORKSPACE</small>
        <nav>
          {links.map(([path, Icon, label]) => (
            <NavLink key={path} to={path}>
              <Icon size={18} />
              {label}
            </NavLink>
          ))}
        </nav>
        <footer>
          <Database size={16} /> 합성 데이터 · v2
          <br />
          {h.data?.dataset_version}
        </footer>
      </aside>
      <main>
        <div className="body">
          <div className="title">
            <h1>{page[2]}</h1>
            <Guide />
            <span
              className={"badge " + (h.isError ? "FAIL" : h.data ? "PASS" : "")}
            >
              ●{" "}
              {h.isError
                ? "서버 연결 실패"
                : h.data
                  ? "서버 연결됨"
                  : "연결 중"}
            </span>
          </div>
          <Routes>
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/wafers" element={<Wafers />} />
            <Route path="/sessions" element={<Sessions />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </div>
      </main>
    </>
  );
}
