-- The interface is now English: rename the default collection created by 0020_ingestion.sql.
-- The code finds it by its fixed id / `is_default`, never by name, so the rename is safe.
-- Each value is changed only if it is still the original Turkish text (a user's own edit is kept).
UPDATE collections
SET name = 'Default'
WHERE is_default
  AND name = 'Varsayılan'
  -- The name is unique case-insensitively; skip the rename if a collection called "Default" already exists.
  AND NOT EXISTS (SELECT 1 FROM collections AS other WHERE lower(other.name) = 'default');

UPDATE collections
SET description = 'Documents uploaded without choosing a collection'
WHERE is_default
  AND description = 'Koleksiyon seçilmeden yüklenen belgeler';
