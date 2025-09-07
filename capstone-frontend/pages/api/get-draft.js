export default async function handler(req, res) {
  const { userId, examId } = req.query;

  try {
    // Call FastAPI backend instead of connecting to MongoDB directly
    const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
    const response = await fetch(`${apiUrl}/draft?userId=${userId}&examId=${examId}`);
    
    if (response.ok) {
      const draft = await response.json();
      res.status(200).json(draft);
    } else if (response.status === 404) {
      res.status(404).json({ message: 'No draft found' });
    } else {
      const errorData = await response.json();
      res.status(response.status).json({ 
        message: 'Failed to fetch draft', 
        error: errorData.detail || 'Unknown error' 
      });
    }
  } catch (error) {
    console.error('Error fetching draft (inside get-draft.js):', error);
    res.status(500).json({ message: 'Failed to fetch draft', error: error.message || error });
  }
}
