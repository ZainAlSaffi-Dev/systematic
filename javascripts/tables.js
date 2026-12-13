// Colour three kinds of cell in every pandas table on the page, so they stand out:
// NaN (a missing value), True and False (a boolean mask).
const CELL_CLASSES = { "NaN": "cell-nan", "True": "cell-true", "False": "cell-false" };

document$.subscribe(() => {
  document.querySelectorAll("table.dataframe td").forEach((cell) => {
    const cellClass = CELL_CLASSES[cell.textContent.trim()];
    if (cellClass) cell.classList.add(cellClass);
  });
});
