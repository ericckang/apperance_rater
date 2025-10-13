import React, { useEffect, useState } from 'react';
import './Notification.css';

interface NotificationProps {
  text: string;
  duration?: number;
}

const Notification: React.FC<NotificationProps> = ({ 
  text, 
  duration = 2000 
}) => {
  const [isVisible, setIsVisible] = useState(false);

  useEffect(() => {
    // Show notification
    setIsVisible(true);

    // Hide notification after duration
    const timer = setTimeout(() => {
      setIsVisible(false);
    }, duration);

    return () => clearTimeout(timer);
  }, [text, duration]);

  return (
    <div className={`notification ${isVisible ? 'visible' : ''}`}>
      <div className="notification-content">
        <div className="notification-icon">📹</div>
        <span className="notification-text">{text}</span>
      </div>
    </div>
  );
};

export default Notification;
