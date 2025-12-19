```mermaid
erDiagram
    DimStaff {
        int StaffID PK
        varchar StaffName
        varchar Role
        date HireDate
        decimal HourlyRate
        char IsActive
    }
    
    DimDate {
        int DateID PK
        date FullDate
        int DayOfWeek
        varchar DayName
        char IsWeekend
        int Month
        varchar MonthName
        int Quarter
        int Year
        char IsHoliday
        varchar HolidayName
        int WeekOfYear
        varchar Season
    }
    
    FactStaffTraining {
        int TrainingID PK
        int StaffID FK
        int DateID FK
        varchar TrainingType
        varchar TrainingProvider
        decimal TrainingDuration
        date CompletionDate
        decimal Score
        varchar PassStatus
        varchar CertificationNumber
        date CertificationExpiry
        decimal Cost
        varchar Instructor
    }
    
    FactStaffTraining }o--|| DimStaff : "for employee"
    FactStaffTraining }o--|| DimDate : "on date"
```