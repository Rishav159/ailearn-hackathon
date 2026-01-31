"""Employee database model and persistence layer."""
from sqlalchemy import create_engine, Column, String, Text, Integer
from sqlalchemy.orm import sessionmaker, Session
from typing import List, Optional
from config import settings
from db_base import Base


class Employee(Base):
    """Employee model."""
    __tablename__ = "employees"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    employee_id = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)
    level = Column(String, nullable=False)  # Level in the company
    department = Column(String, nullable=False)
    slack_user_id = Column(String, nullable=True)
    background_info = Column(Text, nullable=True)
    history_with_company = Column(Text, nullable=True)


class EmployeePersistence:
    """Manages employee persistence."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize employee persistence.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def get_session(self) -> Session:
        """Get a database session."""
        return self.SessionLocal()
    
    def create_employee(
        self,
        employee_id: str,
        name: str,
        role: str,
        level: str,
        department: str,
        slack_user_id: Optional[str] = None,
        background_info: Optional[str] = None,
        history_with_company: Optional[str] = None
    ) -> Employee:
        """
        Create a new employee.
        
        Args:
            employee_id: Unique employee ID
            name: Employee name
            role: Employee role
            level: Level in the company
            department: Department
            slack_user_id: Optional Slack user ID
            background_info: Optional background information
            history_with_company: Optional history with company
        
        Returns:
            Created Employee object
        """
        db = self.get_session()
        try:
            employee = Employee(
                employee_id=employee_id,
                name=name,
                role=role,
                level=level,
                department=department,
                slack_user_id=slack_user_id,
                background_info=background_info,
                history_with_company=history_with_company
            )
            db.add(employee)
            db.commit()
            db.refresh(employee)
            return employee
        finally:
            db.close()
    
    def get_employee(self, employee_id: str) -> Optional[Employee]:
        """
        Get an employee by employee_id.
        
        Args:
            employee_id: Employee ID
        
        Returns:
            Employee object or None if not found
        """
        db = self.get_session()
        try:
            return db.query(Employee).filter(Employee.employee_id == employee_id).first()
        finally:
            db.close()
    
    def get_employee_by_id(self, id: int) -> Optional[Employee]:
        """
        Get an employee by database ID.
        
        Args:
            id: Database ID
        
        Returns:
            Employee object or None if not found
        """
        db = self.get_session()
        try:
            return db.query(Employee).filter(Employee.id == id).first()
        finally:
            db.close()
    
    def get_all_employees(self) -> List[Employee]:
        """
        Get all employees.
        
        Returns:
            List of all Employee objects
        """
        db = self.get_session()
        try:
            return db.query(Employee).order_by(Employee.name).all()
        finally:
            db.close()
    
    def update_employee(
        self,
        employee_id: str,
        name: Optional[str] = None,
        role: Optional[str] = None,
        level: Optional[str] = None,
        department: Optional[str] = None,
        slack_user_id: Optional[str] = None,
        background_info: Optional[str] = None,
        history_with_company: Optional[str] = None
    ) -> Optional[Employee]:
        """
        Update an employee.
        
        Args:
            employee_id: Employee ID to update
            name: Optional new name
            role: Optional new role
            level: Optional new level
            department: Optional new department
            slack_user_id: Optional new Slack user ID
            background_info: Optional new background info
            history_with_company: Optional new history
        
        Returns:
            Updated Employee object or None if not found
        """
        db = self.get_session()
        try:
            employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
            if not employee:
                return None
            
            if name is not None:
                employee.name = name
            if role is not None:
                employee.role = role
            if level is not None:
                employee.level = level
            if department is not None:
                employee.department = department
            if slack_user_id is not None:
                employee.slack_user_id = slack_user_id
            if background_info is not None:
                employee.background_info = background_info
            if history_with_company is not None:
                employee.history_with_company = history_with_company
            
            db.commit()
            db.refresh(employee)
            return employee
        finally:
            db.close()
    
    def delete_employee(self, employee_id: str) -> bool:
        """
        Delete an employee.
        
        Args:
            employee_id: Employee ID to delete
        
        Returns:
            True if deleted, False otherwise
        """
        db = self.get_session()
        try:
            employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
            if not employee:
                return False
            
            db.delete(employee)
            db.commit()
            return True
        finally:
            db.close()


# Global employee persistence instance
_employee_persistence: Optional[EmployeePersistence] = None


def get_employee_persistence() -> EmployeePersistence:
    """Get or create the global employee persistence instance."""
    global _employee_persistence
    if _employee_persistence is None:
        _employee_persistence = EmployeePersistence()
    return _employee_persistence

