export const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

export const TN_DISTRICTS = [
  'Ariyalur', 'Coimbatore', 'Cuddalore', 'Dharmapuri', 'Dindigul', 'Erode',
  'Kanchipuram', 'Kanniyakumari', 'Karur', 'Krishnagiri', 'Madurai',
  'Nagapattinam', 'Namakkal', 'Perambalur', 'Pudukkottai', 'Ramanathapuram',
  'Salem', 'Sivaganga', 'Thanjavur', 'The Nilgiris', 'Theni', 'Thiruvallur',
  'Thiruvarur', 'Tiruchirappalli', 'Tirunelveli', 'Tiruvannamalai', 'Tuticorin',
  'Vellore', 'Villupuram', 'Virudhunagar', 'Tiruppur',
].sort()

export const SEASONS = ['Kharif', 'Rabi', 'Summer', 'Whole Year']

export function formatINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—'
  return '₹' + Math.round(Number(val)).toLocaleString('en-IN')
}
