import { MapContainer, Marker, Popup, TileLayer } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'

const LeafletMap = MapContainer as any
const LeafletTile = TileLayer as any

export default function AnalyticsMap({cells}:{cells:any[]}) {
  return <LeafletMap center={[40.72,-73.94]} zoom={10} scrollWheelZoom={false} style={{height:420,width:'100%'}}>
    <LeafletTile attribution="&copy; OpenStreetMap" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"/>
    {cells.map((c,i)=><Marker key={`${c.latitude_cell}-${c.longitude_cell}-${i}`} position={[Number(c.latitude_cell),Number(c.longitude_cell)]}><Popup>{c.count} aggregate requests</Popup></Marker>)}
  </LeafletMap>
}
