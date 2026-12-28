import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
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
function Waiting() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 3000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <p role="status">
      {slow
        ? "서버를 시작하는 중입니다. 잠시만 기다려 주세요."
        : "서버에 연결하는 중…"}
    </p>
  );
}
export default function Workspace() {
  const cache = useQueryClient();
  const h = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 30000,
    // A deployed server may be asleep, so the first connection waits for it.
    retry: (failures) =>
      failures <
      (import.meta.env.PROD && !cache.getQueryData(["health"]) ? 20 : 1),
    retryDelay: 3000,
  });
  const loc = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [loc.pathname, loc.search]);
  const known = links.find(([path]) => path === loc.pathname);
  const page = known ?? links[0];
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
            {h.data && <Guide />}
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
          {h.data?.demo_mode && (
            <p className="demo-note">
              공개 데모입니다. 합성 데이터를 사용하며, 점검 이력은 서버가 아닌
              이 브라우저에만 저장됩니다.
            </p>
          )}
          {known && !h.data ? (
            h.isError ? (
              <div role="alert" className="alert">
                서버에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요.
                <button type="button" onClick={() => h.refetch()}>
                  다시 시도
                </button>
              </div>
            ) : (
              <Waiting />
            )
          ) : (
            <Routes>
              <Route path="/dashboard" element={<Dashboard />} />
              <Route path="/wafers" element={<Wafers />} />
              <Route path="/sessions" element={<Sessions />} />
              <Route path="/performance" element={<Performance />} />
              <Route
                path="/settings"
                element={<Settings readOnly={h.data?.demo_mode} />}
              />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          )}
        </div>
      </main>
    </>
  );
}
