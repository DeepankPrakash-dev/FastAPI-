from fastapi import FastAPI
from routes import reference, student, search, grade

app = FastAPI(title="Handwriting Grader")

app.include_router(reference.router, tags=["Reference"])
app.include_router(student.router,   tags=["Student"])
app.include_router(search.router,    tags=["Search"])
app.include_router(grade.router,     tags=["Grade"])