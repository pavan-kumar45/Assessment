export default async function handler(req, res) {
  if (req.method === 'POST') {
    const { userId, examId, userAnswerData, timestamp } = req.body;

    try {
      // Call FastAPI backend instead of connecting to MongoDB directly
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
      const response = await fetch(`${apiUrl}/draft`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          userId,
          examId,
          userAnswerData,
          timestamp
        })
      });

      if (response.ok) {
        const result = await response.json();
        res.status(200).json(result);
      } else {
        const errorData = await response.json();
        res.status(response.status).json({ 
          message: 'Failed to save draft', 
          error: errorData.detail || 'Unknown error' 
        });
      }
    } catch (error) {
      console.error('Error saving draft:', error);
      res.status(500).json({ message: 'Failed to save draft', error: error.message || error });
    }
  } else {
    res.status(405).json({ message: 'Method not allowed' });
  }
}
