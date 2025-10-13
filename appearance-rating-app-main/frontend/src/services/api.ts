import axios from 'axios';


const API_BASE_URL = 'https://appearance-rating-vh88.vercel.app';
// const API_BASE_URL = 'http://127.0.0.1:8000';
// http://127.0.0.1:8000


// Create axios instance with default config
const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 300 seconds (5 minutes) timeout for video analysis
});



export const videoAnalysisAPI = {
  // Analyze video from file upload
  async analyzeVideoFile(file: File): Promise<any> {
    const formData = new FormData();
    formData.append('file', file); // 👈 must match backend param name
  
    try {
    const response = await api.post('/analyze-video', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 300000, // 5 minutes for video analysis
      });
      return response.data;
    } catch (error) {
      console.error('Video analysis error:', error);
      throw error;
    }
  },
  // Analyze video from base64 data
  async analyzeVideoBlob(videoBlob: Blob, filename: string = 'video.webm'): Promise<any> {
    // Convert blob to base64
    // const base64Data = await blobToBase64(videoBlob);
    const formData = new FormData();
    formData.append('file', videoBlob, filename);
    // const formData = new FormData();
    // formData.append('video_data', base64Data);
    // formData.append('filename', filename);
    
    try {
      const response = await api.post('/analyze-video', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 300000, // 5 minutes for video analysis
      });
      console.log('Video analysis response in API:', response.data);
      return response.data;
    } catch (error) {
      console.error('Video analysis error:', error);
      throw error;
    }
  },

  // Health check
  async healthCheck(): Promise<any> {
    try {
      const response = await api.get('/health');
      return response.data;
    } catch (error) {
      console.error('Health check error:', error);
      throw error;
    }
  },

  async getRoot(): Promise<any> {
    try {
      const response = await api.get('/');
      return response.data;
    } catch (error) {
      console.error('Root API error:', error);
      throw error;
    }
  },

  async helloWorld(): Promise<any> {
    try {
      const response = await api.post('/hello');
      return response.data;
    } catch (error) {
      console.error('Hello API error:', error);
      throw error;
    }
  },
};

// // Utility function to convert blob to base64
// function blobToBase64(blob: Blob): Promise<string> {
//   return new Promise((resolve, reject) => {
//     const reader = new FileReader();
//     reader.onload = () => {
//       const result = reader.result as string;
//       // Remove data URL prefix (data:video/webm;base64,)
//       const base64 = result.split(',')[1];
//       resolve(base64);
//     };
//     reader.onerror = reject;
//     reader.readAsDataURL(blob);
//   });
// }

export default api;

