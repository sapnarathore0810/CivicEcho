import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function AnalyticsCharts({borough, monthly, category}:{borough:any[];monthly:any[];category:any[]}) {
  return <>
    <div className="panel chart-card"><h2>Complaints by borough</h2><ResponsiveContainer width="100%" height={280}><BarChart data={borough}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" /><YAxis /><Tooltip /><Bar dataKey="count" fill="#93c5fd" radius={[6,6,0,0]} /></BarChart></ResponsiveContainer></div>
    <div className="panel chart-card"><h2>Monthly trend</h2><ResponsiveContainer width="100%" height={280}><LineChart data={monthly}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" /><YAxis /><Tooltip /><Line type="monotone" dataKey="count" stroke="#7c3aed" strokeWidth={3} /></LineChart></ResponsiveContainer></div>
    <div className="panel chart-card wide"><h2>Complaint categories</h2><ResponsiveContainer width="100%" height={280}><BarChart data={category} layout="vertical"><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" /><YAxis type="category" dataKey="name" width={130} /><Tooltip /><Bar dataKey="count" fill="#86efac" radius={[0,6,6,0]} /></BarChart></ResponsiveContainer></div>
  </>
}
