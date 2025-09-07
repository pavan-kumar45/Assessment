export default async function handler(req, res) {
  const { method } = req;

  try {
    const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

    switch (method) {
      case "GET": // Fetch Timer State
        try {
          const { userId, examId } = req.query;
      
          if (!userId || !examId) {
            return res.status(400).json({ success: false, message: "Missing userId or examId" });
          }
      
          // Call FastAPI backend instead of connecting to MongoDB directly
          const response = await fetch(`${apiUrl}/timer?userId=${userId}&examId=${examId}`);
          
          if (response.ok) {
            const result = await response.json();
            res.status(200).json(result);
          } else {
            const errorData = await response.json();
            res.status(response.status).json({ 
              success: false, 
              error: errorData.detail || 'Failed to fetch timer state' 
            });
          }
        } catch (error) {
          console.error("Error fetching timer state:", error);
          res.status(500).json({ success: false, error: "Failed to fetch timer state" });
        }
        break;

      case "POST": // Save Timer State
        try {
          const { userId, examId, remainingTime } = req.body;
          
          if (!userId || !examId || !remainingTime) {
            return res.status(400).json({ success: false, message: "Missing required fields" });
          }
          
          // Call FastAPI backend instead of connecting to MongoDB directly
          const response = await fetch(`${apiUrl}/timer`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              userId,
              examId,
              remainingTime
            })
          });
          
          if (response.ok) {
            const result = await response.json();
            res.status(200).json(result);
          } else {
            const errorData = await response.json();
            res.status(response.status).json({ 
              success: false, 
              error: errorData.detail || 'Failed to save timer' 
            });
          }
        } catch (error) {
          console.error("Failed to save timer:", error);
          res.status(500).json({ success: false, error: "Failed to save timer" });
        }
        break;

      default:
        res.status(400).json({ success: false, error: "Invalid request method" });
        break;
    }
  } catch (error) {
    console.error("Timer API error:", error);
    res.status(500).json({ success: false, error: "Internal server error" });
  }
}
