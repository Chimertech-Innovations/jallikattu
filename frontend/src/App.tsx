import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppStoreProvider } from "@/stores/appStore";
import { MainLayout } from "@/layouts/MainLayout";
import { DashboardPage } from "@/pages/DashboardPage";
import { UploadVideoPage } from "@/pages/UploadVideoPage";
import { AnalysisWorkspacePage } from "@/pages/AnalysisWorkspacePage";
import { BullAnalyticsPage } from "@/pages/BullAnalyticsPage";
import { TamerAnalyticsPage } from "@/pages/TamerAnalyticsPage";
import { EventExplorerPage } from "@/pages/EventExplorerPage";
import { ReportsPage } from "@/pages/ReportsPage";
import { WinnerAnalysisPage } from "@/pages/WinnerAnalysisPage";
import { SettingsPage } from "@/pages/SettingsPage";

export function App() {
  return (
    <AppStoreProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<MainLayout />}>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/upload" element={<UploadVideoPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/sessions/:sessionId" element={<AnalysisWorkspacePage />} />
            <Route path="/sessions/:sessionId/bulls" element={<BullAnalyticsPage />} />
            <Route path="/sessions/:sessionId/bulls/:bullId" element={<BullAnalyticsPage />} />
            <Route path="/sessions/:sessionId/tamers" element={<TamerAnalyticsPage />} />
            <Route path="/sessions/:sessionId/tamers/:tamerId" element={<TamerAnalyticsPage />} />
            <Route path="/sessions/:sessionId/events" element={<EventExplorerPage />} />
            <Route path="/sessions/:sessionId/reports" element={<ReportsPage />} />
            <Route path="/sessions/:sessionId/winners" element={<WinnerAnalysisPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppStoreProvider>
  );
}

export default App;
