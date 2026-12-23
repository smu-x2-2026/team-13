import { useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import {
  BrowserRouter,
  Routes,
  Route,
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
  Layers,
  Database,
} from "lucide-react";
import { api } from "./api/client";
import Dashboard from "./pages/Dashboard";
import Wafers from "./pages/Wafers";
import Sessions from "./pages/Sessions";
import Performance from "./pages/Performance";
import Settings from "./pages/Settings";
import "pretendard/dist/web/static/pretendard-subset.css";
import "./style.css";
const client = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false },
    mutations: { retry: false },
  },
});
const links = [
  ["/", LayoutDashboard, "Dashboard", "공정 현황"],
  ["/wafers", Disc3, "Wafer Analysis", "웨이퍼 분석"],
  ["/sessions", Workflow, "Troubleshooting", "순차 검사"],
  ["/performance", ChartNoAxesCombined, "Performance", "전략 비교"],
  ["/settings", Settings2, "Settings", "검사 설정"],
] as const;
function App() {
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
        <div className="brand">
          <b>
            <Layers size={22} />
          </b>
          FabCheck
        </div>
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
        <header>
          <span>
            PECVD <span className="slash">/</span> SiO₂ 박막 분석
          </span>
          <span
            className={"badge " + (h.isError ? "FAIL" : h.data ? "PASS" : "")}
          >
            ●{" "}
            {h.isError ? "서버 연결 실패" : h.data ? "서버 연결됨" : "연결 중"}
          </span>
        </header>
        <div className="body">
          <div className="title">
            <h1>{page[2]}</h1>
            <span>{page[3]}</span>
          </div>
          <Routes>
            <Route path="/" element={<Dashboard />} />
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
createRoot(document.getElementById("root")!).render(
  <QueryClientProvider client={client}>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </QueryClientProvider>,
);
