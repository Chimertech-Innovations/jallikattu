import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChartsPayload } from "@/types/api";
import { Card, CardHeader, EmptyState } from "@/components/ui";

const COLORS = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444", "#8B5CF6"];

export function SessionCharts({ charts }: { charts: ChartsPayload | null }) {
  if (!charts || !charts.has_data) {
    return (
      <EmptyState
        title="No visual analytics yet"
        description="Run video analysis to generate real time-series and distribution charts from tracked bulls, tamers, and interactions."
      />
    );
  }

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card>
        <CardHeader
          title="Entries, Tamer Activity & Interactions Over Time"
          subtitle="Time-bucketed observations derived from processed frames"
        />
        <div className="h-64 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={charts.timeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
              <XAxis dataKey="bucket" fontSize={11} />
              <YAxis fontSize={11} allowDecimals={false} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="bull_entries" name="Bull Entries" stroke="#10B981" strokeWidth={2} />
              <Line type="monotone" dataKey="active_tamers" name="Active Tamers" stroke="#3B82F6" strokeWidth={2} />
              <Line type="monotone" dataKey="interactions" name="Interactions" stroke="#F59E0B" strokeWidth={2} />
              <Line type="monotone" dataKey="safety_flags" name="Safety Flags" stroke="#EF4444" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Bull-Wise Interaction Count"
          subtitle="Unique tamers & interaction count per tracked bull"
        />
        <div className="h-64 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={charts.bull_interaction_counts}>
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
              <XAxis dataKey="bull_id" fontSize={11} />
              <YAxis fontSize={11} allowDecimals={false} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="interactions" name="Interactions" fill="#10B981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="unique_tamers" name="Unique Tamers" fill="#3B82F6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Anatomical Contact Observation Distribution"
          subtitle="Breakdown by detected bull region or general body contact"
        />
        <div className="h-64 p-4">
          {charts.anatomical_distribution.length === 0 ? (
            <div className="flex h-full items-center justify-center text-xs text-slate-500">
              No anatomical contact observations recorded.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={charts.anatomical_distribution}
                  dataKey="count"
                  nameKey="region"
                  cx="50%"
                  cy="50%"
                  outerRadius={80}
                  label
                >
                  {charts.anatomical_distribution.map((_, idx) => (
                    <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
              </PieChart>
            </ResponsiveContainer>
          )}
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Interaction Duration & Confidence Distribution"
          subtitle="Observed contact duration buckets & model confidence scores"
        />
        <div className="grid h-64 grid-cols-2 gap-2 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={charts.duration_distribution}>
              <XAxis dataKey="range" fontSize={10} />
              <YAxis fontSize={10} allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" name="Duration" fill="#F59E0B" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={charts.confidence_distribution}>
              <XAxis dataKey="range" fontSize={10} />
              <YAxis fontSize={10} allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" name="Confidence" fill="#3B82F6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
