package ai.nxrt.playground

import ai.nxrt.Model
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class WorkflowFormTest {
    private val batch = WorkflowForm.Axis("batch")
    private val dims = listOf(Model.Dimension.Symbol("batch"), Model.Dimension.Any)
    private val form = WorkflowForm(Model.TensorPorts(
        mapOf(
            "a" to Model.Port("int64", dims, true),
            "b" to Model.Port("float32", dims, true),
            "c" to Model.Port("bool", emptyList(), false),
        ),
        emptyMap(),
    ))

    @Test fun workflowInputs() {
        val width = WorkflowForm.Axis("b", 1)
        assertEquals(listOf(batch, WorkflowForm.Axis("a", 1), width), form.axes)
        val inputs = form.feeds(mapOf("a" to "1,2"), mapOf(batch to "2", width to "3"))
        assertArrayEquals(longArrayOf(2, 1), inputs.getValue("a").shape)
        assertArrayEquals(longArrayOf(2, 3), inputs.getValue("b").shape)
        assertNull(inputs["c"])
        assertArrayEquals(byteArrayOf(1), form.feeds(mapOf("c" to "true"), emptyMap()).getValue("c").data)
    }

    @Test fun invalidInputs() {
        assertThrows(IllegalArgumentException::class.java) { form.feeds(mapOf("a" to "1,2"), emptyMap()) }
        assertThrows(IllegalArgumentException::class.java) { form.feeds(emptyMap(), mapOf(batch to "-2")) }
        assertThrows(IllegalArgumentException::class.java) { form.feeds(emptyMap(), mapOf(batch to "500001")) }
    }
}
