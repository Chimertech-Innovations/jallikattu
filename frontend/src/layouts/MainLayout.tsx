import React from "react";
import { NavLink, Outlet, useParams } from "react-router-dom";
import {
  Activity,
  Award,
  BarChart3,
  FileSpreadsheet,
  LayoutDashboard,
  Moon,
  Search,
  Settings,
  Sun,
  Upload,
  Users,
  Video,
} from "lucide-react";
import { useAppStore } from "@/stores/appStore";
import { cn } from "@/components/ui";

export function MainLayout() {
  const { darkMode, toggleDarkMode } = useAppStore();
  const { sessionId } = useParams();

  const globalLinks = [
    { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
    { to: "/upload", label: "Upload Video", icon: Upload },
    { to: "/settings", label: "Settings", icon: Settings },
  ];

  const sessionLinks = sessionId
    ? [
        { to: `/sessions/${sessionId}`, label: "Workspace", icon: Video, end: true },
        { to: `/sessions/${sessionId}/bulls`, label: "Bull Analytics", icon: Activity },
        { to: `/sessions/${sessionId}/tamers`, label: "Tamer Analytics", icon: Users },
        { to: `/sessions/${sessionId}/events`, label: "Event Explorer", icon: Search },
        { to: `/sessions/${sessionId}/winners`, label: "Winner Analysis", icon: Award },
        { to: `/sessions/${sessionId}/reports`, label: "Reports", icon: FileSpreadsheet },
      ]
    : [];

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <aside className="no-print hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:flex">
        <div className="flex items-center gap-2.5 border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-600 text-white">
            <BarChart3 className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight">Jallikattu AI</div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Event Video Analytics
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-6 px-3 py-5">
          <div>
            <div className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Platform
            </div>
            <div className="space-y-1">
              {globalLinks.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) =>
                      cn(
                        "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                        isActive
                          ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300"
                          : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                      )
                    }
                  >
                    <Icon className="h-4 w-4" />
                    {item.label}
                  </NavLink>
                );
              })}
            </div>
          </div>

          {sessionLinks.length > 0 && (
            <div>
              <div className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Session {sessionId}
              </div>
              <div className="space-y-1">
                {sessionLinks.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.end}
                      className={({ isActive }) =>
                        cn(
                          "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                          isActive
                            ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300"
                            : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                        )
                      }
                    >
                      <Icon className="h-4 w-4" />
                      {item.label}
                    </NavLink>
                  );
                })}
              </div>
            </div>
          )}
        </nav>

        <div className="border-t border-slate-200 p-4 dark:border-slate-800">
          <button
            onClick={toggleDarkMode}
            className="flex w-full items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <span>{darkMode ? "Dark Mode" : "Light Mode"}</span>
            {darkMode ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
          </button>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="no-print flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900 lg:hidden">
          <span className="text-sm font-bold">Jallikattu AI</span>
          <div className="flex items-center gap-3 text-xs">
            <NavLink to="/">Dashboard</NavLink>
            <NavLink to="/upload">Upload</NavLink>
            <NavLink to="/settings">Settings</NavLink>
            <button onClick={toggleDarkMode} className="rounded p-1">
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-5 lg:p-7">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
