{#
  Post-hook for incremental models keyed on complaint_id.
  Complaints CFPB removes from the public data are marked removed_at in raw
  and drop out of stg_complaints, so delete+insert never sees them again.
  This deletes them from the model instead.
#}
{% macro delete_removed_complaints() %}
delete from {{ this }}
where complaint_id in (
    select complaint_id from {{ source('raw', 'complaints') }} where removed_at is not null
)
{% endmacro %}
